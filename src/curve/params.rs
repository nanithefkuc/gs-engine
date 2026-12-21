//! Curve interpolation bounds, hard-decision AG GS parameter selection, and KV budget ceilings.

use fgf::FieldBuffer;

use crate::curve::geometry::Geometry;
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, checked_triangular};
use crate::kv::Budget;
use crate::params::{InterpolationBounds, Limits, monomials_u128};

/// Target `Y`-degree and divisor-degree box `(y_degree, degree_bound)` for curve
/// interpolation over a filtration `B_Delta` of degree `Delta = degree_bound`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    y_degree: usize,
    degree_bound: usize,
}

impl Bounds {
    /// Construct curve interpolation bounds `(y_degree, degree_bound)`.
    #[must_use]
    pub const fn new(y_degree: usize, degree_bound: usize) -> Self {
        Self {
            y_degree,
            degree_bound,
        }
    }

    /// Construct minimal bounds whose Riemann–Roch dimension lower bound
    /// strictly exceeds `constraints`, subject to `y_degree <= max_y_degree`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if `constraints + 1` or the
    /// resulting degree bound overflows `usize`.
    pub fn for_cost(
        genus: usize,
        divisor_degree: usize,
        constraints: usize,
        max_y_degree: usize,
    ) -> Result<Self, Error> {
        let target = (constraints as u128) + 1;
        if usize::try_from(target).is_err() {
            return Err(Error::GeometryOverflow {
                resource: "curve interpolation monomials",
            });
        }
        if divisor_degree == 0 {
            return for_cost_degree_zero(genus, constraints, max_y_degree);
        }
        let tilde = InterpolationBounds::for_cost(divisor_degree, constraints, max_y_degree)?;
        let degree_bound = checked_add(
            tilde.weighted_degree(),
            genus,
            "curve interpolation degree bound",
        )?;
        Ok(Self {
            y_degree: tilde.y_degree(),
            degree_bound,
        })
    }

    /// Maximum allowed `Y`-degree `l`.
    #[must_use]
    pub const fn y_degree(&self) -> usize {
        self.y_degree
    }

    /// Target interpolation divisor degree bound `Delta = deg(B)`.
    #[must_use]
    pub const fn degree_bound(&self) -> usize {
        self.degree_bound
    }

    /// Riemann–Roch lower bound on `sum_{j=0..=l} dim L(B_Delta - j G)`.
    ///
    /// Exact for genus `0` and provably conservative for every curve of genus
    /// `genus` with `dim L(G) >= 1`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if the lower bound overflows `usize`.
    pub fn guaranteed_dimension(
        &self,
        genus: usize,
        divisor_degree: usize,
    ) -> Result<usize, Error> {
        let count =
            rr_dimension_lower_bound(genus, divisor_degree, self.y_degree, self.degree_bound)
                .ok_or(Error::GeometryOverflow {
                    resource: "curve interpolation monomials",
                })?;
        usize::try_from(count).map_err(|_| Error::GeometryOverflow {
            resource: "curve interpolation monomials",
        })
    }
}

fn for_cost_degree_zero(
    genus: usize,
    constraints: usize,
    max_y_degree: usize,
) -> Result<Bounds, Error> {
    let cap_plus_one = (max_y_degree as u128) + 1;
    let c128 = constraints as u128;
    if cap_plus_one > c128 {
        // Degree 0 already gives dim L(0) = 1 per j-layer, so l + 1 > constraints.
        let y_degree = constraints;
        return Ok(Bounds::new(y_degree, 0));
    }
    // Need (max_y_degree + 1) * (Delta + 1 - genus) > constraints.
    let per_layer_needed = c128 / cap_plus_one + 1;
    let delta_minus_g =
        usize::try_from(per_layer_needed - 1).map_err(|_| Error::GeometryOverflow {
            resource: "curve interpolation degree bound",
        })?;
    let degree_bound = checked_add(delta_minus_g, genus, "curve interpolation degree bound")?;
    let per_layer = (degree_bound - genus + 1) as u128;
    let min_l = usize::try_from(c128 / per_layer).map_err(|_| Error::GeometryOverflow {
        resource: "curve interpolation y_degree",
    })?;
    Ok(Bounds::new(min_l.min(max_y_degree), degree_bound))
}

/// Monotonic Riemann–Roch lower bound on `sum_{j=0..=l} dim L(B_Delta - j G)`
/// for pinned filtration `B_Delta = j_* G + (Delta - j_* deg(G)) A` and `dim L(G) >= 1`.
pub(crate) fn rr_dimension_lower_bound(
    genus: usize,
    divisor_degree: usize,
    y_degree: usize,
    degree_bound: usize,
) -> Option<u128> {
    if divisor_degree == 0 {
        let per_layer = if degree_bound >= genus {
            ((degree_bound - genus) as u128).checked_add(1)?
        } else {
            1u128
        };
        return ((y_degree as u128).checked_add(1)?).checked_mul(per_layer);
    }

    let base = if let Some(tilde_d) = degree_bound.checked_sub(genus) {
        monomials_u128(divisor_degree, y_degree, tilde_d)?
    } else {
        0u128
    };

    // At j_* = min(l, Delta / deg(G)), B_Delta - j_* G = (Delta - j_* deg(G)) A is effective,
    // so dim L(B_Delta - j_* G) >= 1 even when Delta - j_* deg(G) < genus.
    let j_star = y_degree.min(degree_bound / divisor_degree);
    let rem = degree_bound - j_star * divisor_degree;
    if rem < genus {
        base.checked_add(1)
    } else {
        Some(base)
    }
}

/// Validated hard-decision AG Guruswami–Sudan parameter tuple.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardParams {
    code_length: usize,
    dimension: usize,
    divisor_degree: usize,
    genus: usize,
    radius: usize,
    multiplicity: usize,
    y_degree: usize,
    degree_bound: usize,
}

impl HardParams {
    /// Validate an explicit hard-decision AG GS parameter tuple against
    /// `geometry`, interpolation space, agreement bound, and `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`],
    /// [`Error::InsufficientInterpolationSpace`], or
    /// [`Error::InsufficientAgreement`].
    pub fn new<F: FieldBuffer>(
        geometry: &Geometry<F>,
        radius: usize,
        multiplicity: usize,
        y_degree: usize,
        degree_bound: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let code_length = geometry.code_length();
        let dimension = geometry.dimension();
        let divisor_degree = geometry.divisor_degree();
        let genus = geometry.genus();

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

        let s_tri = checked_triangular(multiplicity, "curve gs constraints")?;
        let constraints = checked_mul(code_length, s_tri, "curve gs constraints")?;
        if constraints > limits.max_constraints() {
            return Err(Error::ResourceLimit {
                resource: "constraints",
                required: constraints,
                limit: limits.max_constraints(),
            });
        }

        let bounds = Bounds::new(y_degree, degree_bound);
        let monomials = bounds.guaranteed_dimension(genus, divisor_degree)?;
        if monomials <= constraints {
            return Err(Error::InsufficientInterpolationSpace {
                monomials,
                constraints,
            });
        }

        let agree = code_length.saturating_sub(radius);
        let score = checked_mul(multiplicity, agree, "curve gs agreement score")?;
        if degree_bound >= score {
            return Err(Error::InsufficientAgreement {
                weighted_degree: degree_bound,
                agreement_score: score,
            });
        }

        Ok(Self {
            code_length,
            dimension,
            divisor_degree,
            genus,
            radius,
            multiplicity,
            y_degree,
            degree_bound,
        })
    }

    /// Search for feasible AG GS parameters achieving at least `radius` on
    /// `geometry` within `limits`.
    ///
    /// Selection depends strictly on `(code_length, dimension, divisor_degree,
    /// genus, radius, limits)` and never reads SIMD backend state.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoFeasibleParameters`], [`Error::ResourceLimit`], or
    /// [`Error::GeometryOverflow`].
    pub fn search<F: FieldBuffer>(
        geometry: &Geometry<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let code_length = geometry.code_length();
        let dimension = geometry.dimension();
        let divisor_degree = geometry.divisor_degree();
        let genus = geometry.genus();

        let Some(agree) = code_length.checked_sub(radius).filter(|&count| count > 0) else {
            return Err(Error::NoFeasibleParameters {
                active: code_length,
                dimension,
                radius,
            });
        };

        if divisor_degree > 0
            && (agree as u128) * (agree as u128) <= (code_length as u128) * (divisor_degree as u128)
        {
            return Err(Error::NoFeasibleParameters {
                active: code_length,
                dimension,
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

        search_feasible_curve_tuple(
            code_length,
            dimension,
            divisor_degree,
            genus,
            radius,
            agree,
            limits,
        )
    }

    /// Evaluation support length `n`.
    #[must_use]
    pub const fn code_length(&self) -> usize {
        self.code_length
    }

    /// Code dimension `k = dim L(G)`.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Code divisor degree `deg(G)`.
    #[must_use]
    pub const fn divisor_degree(&self) -> usize {
        self.divisor_degree
    }

    /// Curve genus `g`.
    #[must_use]
    pub const fn genus(&self) -> usize {
        self.genus
    }

    /// Target Hamming decoding radius.
    #[must_use]
    pub const fn radius(&self) -> usize {
        self.radius
    }

    /// Uniform interpolation multiplicity `s`.
    #[must_use]
    pub const fn multiplicity(&self) -> usize {
        self.multiplicity
    }

    /// Maximum allowed `Y`-degree `l`.
    #[must_use]
    pub const fn y_degree(&self) -> usize {
        self.y_degree
    }

    /// Target interpolation divisor degree bound `b = deg(B)`.
    #[must_use]
    pub const fn degree_bound(&self) -> usize {
        self.degree_bound
    }

    /// Largest decoding radius guaranteed by `(multiplicity, degree_bound, code_length)`.
    #[must_use]
    pub const fn guaranteed_radius(&self) -> usize {
        if let Some(quotient) = self.degree_bound.checked_div(self.multiplicity) {
            self.code_length.saturating_sub(quotient + 1)
        } else {
            0
        }
    }

    /// Corresponding [`Bounds`].
    #[must_use]
    pub const fn bounds(&self) -> Bounds {
        Bounds::new(self.y_degree, self.degree_bound)
    }
}

fn search_feasible_curve_tuple(
    code_length: usize,
    dimension: usize,
    divisor_degree: usize,
    genus: usize,
    radius: usize,
    agree: usize,
    limits: Limits,
) -> Result<HardParams, Error> {
    let mut best: Option<(HardParams, [u128; 5])> = None;
    let mut first_limit: Option<(&'static str, usize, usize)> = None;
    let y_cap_bound = (limits.max_y_degree() as u128)
        .checked_add(1)
        .and_then(|lp1| lp1.checked_mul(agree as u128))
        .and_then(|prod| prod.checked_mul(2));

    for mult in 1..=limits.max_multiplicity() {
        let Ok(tri) = checked_triangular(mult, "curve gs constraints") else {
            return finish_search_overflow(best, first_limit, "curve gs constraints");
        };
        let Ok(constraints) = checked_mul(code_length, tri, "curve gs constraints") else {
            return finish_search_overflow(best, first_limit, "curve gs constraints");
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

        let Ok(agree_score) = checked_mul(mult, agree, "curve gs agreement score") else {
            return finish_search_overflow(best, first_limit, "curve gs agreement score");
        };
        let d_max = agree_score - 1;

        let candidate = find_minimal_pair(
            genus,
            divisor_degree,
            constraints,
            d_max,
            limits.max_y_degree(),
            &mut first_limit,
        );

        if let Some((y_deg, deg_bound)) = candidate {
            let bounds = Bounds::new(y_deg, deg_bound);
            if bounds.guaranteed_dimension(genus, divisor_degree).is_err() {
                return finish_search_overflow(best, first_limit, "curve interpolation monomials");
            }
            let key = search_candidate_key(constraints, mult, y_deg, deg_bound);
            let params = HardParams {
                code_length,
                dimension,
                divisor_degree,
                genus,
                radius,
                multiplicity: mult,
                y_degree: y_deg,
                degree_bound: deg_bound,
            };
            if best.is_none_or(|(_, current)| key < current) {
                best = Some((params, key));
            }
        }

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

fn find_minimal_pair(
    genus: usize,
    divisor_degree: usize,
    constraints: usize,
    d_max: usize,
    max_y_degree: usize,
    first_limit: &mut Option<(&'static str, usize, usize)>,
) -> Option<(usize, usize)> {
    let c128 = constraints as u128;
    let upper_l = if let Some(quotient) = d_max.checked_div(divisor_degree) {
        let max_h = quotient.max(1);
        let max_dim = rr_dimension_lower_bound(genus, divisor_degree, max_h, d_max);
        if max_dim.is_some_and(|count| count <= c128) {
            return None;
        }
        let mut lo = 1usize;
        let mut hi = max_h;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if rr_dimension_lower_bound(genus, divisor_degree, mid, d_max)
                .is_none_or(|count| count > c128)
            {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        if lo > max_y_degree {
            first_limit.get_or_insert(("y_degree", lo, max_y_degree));
            return None;
        }
        lo
    } else {
        // For degree 0, each j-layer adds max(1, d_max + 1 - genus), so at most constraints + 1 layers suffice.
        let per = if d_max >= genus {
            ((d_max - genus) as u128) + 1
        } else {
            1u128
        };
        let min_l = usize::try_from((c128 / per).max(1)).ok()?;
        if min_l > max_y_degree {
            first_limit.get_or_insert(("y_degree", min_l, max_y_degree));
            return None;
        }
        min_l
    };

    // Minimize degree_bound in 0..=d_max at chosen y_degree = upper_l.
    let mut d_lo = 0usize;
    let mut d_hi = d_max;
    while d_lo < d_hi {
        let mid = d_lo + (d_hi - d_lo) / 2;
        if rr_dimension_lower_bound(genus, divisor_degree, upper_l, mid)
            .is_none_or(|count| count > c128)
        {
            d_hi = mid;
        } else {
            d_lo = mid + 1;
        }
    }
    Some((upper_l, d_lo))
}

const fn search_candidate_key(
    constraints: usize,
    mult: usize,
    y_deg: usize,
    degree_bound: usize,
) -> [u128; 5] {
    let l1 = (y_deg as u128) + 1;
    [
        (constraints as u128) * l1,
        l1 * l1,
        mult as u128,
        y_deg as u128,
        degree_bound as u128,
    ]
}

fn finish_search_result(
    best: Option<(HardParams, [u128; 5])>,
    first_limit: Option<(&'static str, usize, usize)>,
    max_multiplicity: usize,
) -> Result<HardParams, Error> {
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

fn finish_search_overflow(
    best: Option<(HardParams, [u128; 5])>,
    first_limit: Option<(&'static str, usize, usize)>,
    resource: &'static str,
) -> Result<HardParams, Error> {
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

/// Exact worst-case Hasse constraint cost implied by `budget` under `limits`.
///
/// For `Budget::Cost(c)`, returns `min(c, limits.max_constraints())`.
/// For `Budget::Sum(s)` with `m_max = limits.max_multiplicity()`, convexity of
/// `m*(m+1)/2` achieves its maximum at
/// `floor(s / m_max) * C(m_max + 1, 2) + C((s % m_max) + 1, 2)`,
/// bounded by `limits.max_constraints()`.
#[must_use]
pub(crate) fn worst_case_budget_cost(budget: Budget, limits: Limits) -> usize {
    let cap = limits.max_constraints() as u128;
    let raw: u128 = match budget {
        Budget::Cost(c) => c as u128,
        Budget::Sum(s) => {
            let m_max = limits.max_multiplicity();
            if s == 0 || m_max == 0 {
                0
            } else {
                let s128 = s as u128;
                let m128 = m_max as u128;
                let q = s128 / m128;
                let r = s128 % m128;
                let tri_m = m128.saturating_mul(m128 + 1) / 2;
                let tri_r = r.saturating_mul(r + 1) / 2;
                q.saturating_mul(tri_m).saturating_add(tri_r)
            }
        }
    };
    usize::try_from(raw.min(cap)).unwrap_or(limits.max_constraints())
}

/// Largest single-entry multiplicity `m` with `m*(m+1)/2 <= cost`.
#[must_use]
pub(crate) fn max_mult_for_cost(cost: usize) -> usize {
    if cost == 0 {
        return 0;
    }
    // Binary search for largest m with m*(m+1)/2 <= cost.
    let target = cost as u128;
    let mut lo = 1u128;
    let mut hi = (target.isqrt()).saturating_mul(2).max(2);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let tri = mid.saturating_mul(mid + 1) / 2;
        if tri <= target {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    usize::try_from(lo).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use fgf::FiniteField;
    use fgf::binary::Polynomial as BinPoly;
    use funcfield::curves;
    use funcfield::divisor::Divisor;
    use funcfield::params::Limits as FfLimits;

    use super::*;

    type Gf4 = FiniteField<2, 2, BinPoly<0b111>>;

    const GENEROUS: Limits = Limits::new(32, 32, 100_000, usize::MAX, usize::MAX, 100_000, 128);

    #[test]
    fn bounds_for_cost_and_budget_helpers_handle_edges() {
        // Genus 0 matches InterpolationBounds exactly.
        let b0 = Bounds::for_cost(0, 3, 45, 16).unwrap();
        assert_eq!(b0.y_degree(), 3);
        assert_eq!(b0.degree_bound(), 15);
        assert_eq!(b0.guaranteed_dimension(0, 3).unwrap(), 46);

        // Positive genus shifts degree_bound by genus.
        let b1 = Bounds::for_cost(2, 3, 45, 16).unwrap();
        assert_eq!(b1.y_degree(), 3);
        assert_eq!(b1.degree_bound(), 17);
        assert!(b1.guaranteed_dimension(2, 3).unwrap() > 45);

        // Degree-0 divisor: low cost fits at degree 0; high cost raises degree_bound.
        let bd0_small = Bounds::for_cost(1, 0, 3, 5).unwrap();
        assert_eq!(bd0_small, Bounds::new(3, 0));
        assert_eq!(bd0_small.guaranteed_dimension(1, 0).unwrap(), 4);

        let bd0_big = Bounds::for_cost(2, 0, 10, 3).unwrap();
        assert!(bd0_big.y_degree() <= 3);
        assert!(bd0_big.guaranteed_dimension(2, 0).unwrap() > 10);

        // Overflow checks.
        assert!(matches!(
            Bounds::for_cost(0, 1, usize::MAX, 4),
            Err(Error::GeometryOverflow { .. })
        ));
        assert!(matches!(
            Bounds::new(usize::MAX, 1).guaranteed_dimension(0, 0),
            Err(Error::GeometryOverflow { .. })
        ));

        // Worst-case budget cost exact formulas (including Budget::Sum(4) -> 10).
        let lim8 = Limits::new(8, 16, 1000, 0, 0, 0, 0);
        assert_eq!(worst_case_budget_cost(Budget::Sum(4), lim8), 10);
        assert_eq!(worst_case_budget_cost(Budget::Sum(0), lim8), 0);
        assert_eq!(worst_case_budget_cost(Budget::Cost(60), lim8), 60);
        assert_eq!(
            worst_case_budget_cost(Budget::Cost(5000), lim8),
            lim8.max_constraints()
        );
        let lim2 = Limits::new(2, 16, 1000, 0, 0, 0, 0);
        assert_eq!(worst_case_budget_cost(Budget::Sum(4), lim2), 6);
        let lim3 = Limits::new(3, 16, 1000, 0, 0, 0, 0);
        assert_eq!(worst_case_budget_cost(Budget::Sum(4), lim3), 7);

        // max_mult_for_cost exact inverse of triangular numbers.
        assert_eq!(max_mult_for_cost(0), 0);
        assert_eq!(max_mult_for_cost(1), 1);
        assert_eq!(max_mult_for_cost(2), 1);
        assert_eq!(max_mult_for_cost(3), 2);
        assert_eq!(max_mult_for_cost(9), 3);
        assert_eq!(max_mult_for_cost(10), 4);
        assert_eq!(max_mult_for_cost(55), 10);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn hard_params_new_and_search_cover_degree_zero_and_limits() {
        let curve = curves::hermitian::<Gf4>(FfLimits::new()).unwrap();
        let field = curve.into_field();
        let p_inf = field.infinite_places()[0].clone();
        let places: alloc::vec::Vec<_> = field
            .rational_places(FfLimits::new())
            .unwrap()
            .into_iter()
            .filter(|p| p.key() != p_inf.key())
            .collect();

        // Positive degree G = 3 P_inf (n = 8, g = 1, k = 3).
        let space = field
            .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 3), FfLimits::new())
            .unwrap();
        let geom = Geometry::new(space, places.clone(), FfLimits::new()).unwrap();

        let p = HardParams::search(&geom, 2, GENEROUS).unwrap();
        assert!(p.guaranteed_radius() >= 2);
        assert_eq!(p.code_length(), 8);
        assert_eq!(p.dimension(), 3);
        assert_eq!(p.divisor_degree(), 3);
        assert_eq!(p.genus(), 1);
        assert_eq!(p.radius(), 2);

        // Beyond Johnson bound fails with NoFeasibleParameters.
        assert!(matches!(
            HardParams::search(&geom, 4, GENEROUS),
            Err(Error::NoFeasibleParameters { .. })
        ));
        assert!(matches!(
            HardParams::search(&geom, 8, GENEROUS),
            Err(Error::NoFeasibleParameters { .. })
        ));

        // Resource limits in search and new.
        assert!(matches!(
            HardParams::search(&geom, 2, Limits::new(0, 8, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "multiplicity",
                ..
            })
        ));
        assert!(matches!(
            HardParams::search(&geom, 2, Limits::new(8, 0, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                ..
            })
        ));
        assert!(matches!(
            HardParams::search(&geom, 2, Limits::new(8, 1, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                ..
            })
        ));
        assert!(matches!(
            HardParams::search(&geom, 2, Limits::new(8, 8, 7, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "constraints",
                ..
            })
        ));
        assert!(matches!(
            HardParams::new(&geom, 2, 1, 1, 2, GENEROUS),
            Err(Error::InsufficientInterpolationSpace { .. })
        ));
        assert!(matches!(
            HardParams::new(&geom, 2, 1, 2, 6, GENEROUS),
            Err(Error::InsufficientAgreement { .. })
        ));
        assert!(matches!(
            HardParams::new(&geom, 2, 0, 1, 0, GENEROUS),
            Err(Error::InsufficientAgreement { .. })
        ));
        let ok = HardParams::new(
            &geom,
            2,
            p.multiplicity(),
            p.y_degree(),
            p.degree_bound(),
            GENEROUS,
        )
        .unwrap();
        assert_eq!(ok, p);
        assert!(matches!(
            HardParams::new(&geom, 2, 5, 2, 20, Limits::new(2, 8, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "multiplicity",
                ..
            })
        ));
        assert!(matches!(
            HardParams::new(&geom, 2, 1, 5, 20, Limits::new(8, 2, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                ..
            })
        ));
        assert!(matches!(
            HardParams::new(&geom, 2, 1, 2, 20, Limits::new(8, 8, 4, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "constraints",
                ..
            })
        ));

        // Degree-0 divisor G = 0 (repetition code, k = 1, d_G = 0).
        let space0 = field
            .riemann_roch_space(&field.zero_divisor(), FfLimits::new())
            .unwrap();
        let geom0 = Geometry::new(space0, places, FfLimits::new()).unwrap();
        let p0 = HardParams::search(&geom0, 7, GENEROUS).unwrap();
        assert_eq!(p0.multiplicity(), 1);
        assert_eq!(p0.degree_bound(), 0);
        assert_eq!(p0.guaranteed_radius(), 7);
        assert_eq!(Bounds::new(1, 0).guaranteed_dimension(2, 3).unwrap(), 1);
        assert!(matches!(
            HardParams::search(&geom0, 7, Limits::new(1, 3, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                ..
            })
        ));
        assert!(matches!(
            HardParams::search(&geom, 2, Limits::new(1, 8, 1000, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "multiplicity",
                ..
            })
        ));
        // Huge max_multiplicity with tight max_y_degree exits cleanly.
        assert!(matches!(
            HardParams::search(&geom, 3, Limits::new(usize::MAX, 2, usize::MAX, 0, 0, 0, 0)),
            Err(Error::ResourceLimit {
                resource: "y_degree",
                ..
            })
        ));
        // Unbounded limits trigger overflow cleanly when searching impossible-for-small-s.
        assert!(matches!(
            Bounds::for_cost(usize::MAX, 0, 20, 2),
            Err(Error::GeometryOverflow { .. })
        ));
    }
}
