//! Public [`Interpolator`], [`Workspace`], and [`Report`] surface.

use alloc::vec::Vec;

use butterfly_fft::ntt::NttPlan;
use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::{BivariatePolynomial, Polynomial};

use crate::cost::{GeneralCostKey, InterpolationRoute, select_general_route};
use crate::domain::{GeometryScratch, PreparedGeometry};
use crate::error::Error;
use crate::geometry::checked_mul;
use crate::interpolation::MatrixView;
use crate::interpolation::koetter::{
    KoetterScratch, interpolate_koetter_into, interpolate_koetter_uniform_into,
};
use crate::interpolation::module::{
    ModuleScratch, interpolate_module_into, interpolate_uniform_module_into,
};
use crate::interpolation::verify::{actual_y_degree, verify_hasse_rows};
use crate::params::{InterpolationBounds, Limits, Resources, validate_limits_and_resources};

/// Telemetry returned by one call to [`Interpolator::interpolate_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    bounds: InterpolationBounds,
    constraints: usize,
    weighted_degree: usize,
    y_degree: usize,
}

impl Report {
    pub(crate) const fn new(
        bounds: InterpolationBounds,
        constraints: usize,
        weighted_degree: usize,
        y_degree: usize,
    ) -> Self {
        Self {
            bounds,
            constraints,
            weighted_degree,
            y_degree,
        }
    }

    /// Caller-requested or calibrated interpolation bounds.
    #[must_use]
    pub const fn bounds(&self) -> InterpolationBounds {
        self.bounds
    }

    /// Number of Hasse constraints satisfied.
    #[must_use]
    pub const fn constraints(&self) -> usize {
        self.constraints
    }

    /// Actual `(1, y_weight)`-weighted degree of the emitted bivariate polynomial.
    #[must_use]
    pub const fn weighted_degree(&self) -> usize {
        self.weighted_degree
    }

    /// Actual `Y`-degree of the emitted bivariate polynomial.
    #[must_use]
    pub const fn y_degree(&self) -> usize {
        self.y_degree
    }
}

/// Caller-owned reusable workspace for general multiplicity interpolation.
#[derive(Debug)]
pub struct Workspace<F: FieldBuffer> {
    pub(crate) geometry: GeometryScratch<F>,
    pub(crate) koetter: KoetterScratch<F>,
    pub(crate) module: ModuleScratch<F>,
    pub(crate) uniform_values: Vec<Elem<F>>,
    pub(crate) row_bank: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> Workspace<F> {
    #[allow(clippy::unnecessary_wraps)]
    pub(crate) fn new() -> Result<Self, Error> {
        Ok(Self {
            geometry: GeometryScratch::new(),
            koetter: KoetterScratch::new(),
            module: ModuleScratch::new(),
            uniform_values: Vec::new(),
            row_bank: Vec::new(),
        })
    }
}

/// Prepared general nonuniform multiplicity interpolator over a fixed coordinate domain.
#[derive(Clone, Debug)]
pub struct Interpolator<F: FieldBuffer> {
    geometry: PreparedGeometry<F>,
    limits: Limits,
}

impl<F: FieldBuffer> Interpolator<F> {
    /// Construct an interpolator over arbitrary or structured `domain` for any field.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if domain precomputation storage fails.
    pub fn new(domain: EvaluationDomain<F>, limits: Limits) -> Result<Self, Error> {
        Ok(Self {
            geometry: PreparedGeometry::from_domain(domain)?,
            limits,
        })
    }

    /// Construct an interpolator with binary additive-FFT acceleration when applicable.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if transform precomputation storage fails.
    pub fn new_binary(domain: EvaluationDomain<F>, limits: Limits) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        Ok(Self {
            geometry: PreparedGeometry::from_binary_domain(domain)?,
            limits,
        })
    }

    /// Construct an interpolator over multiplicative coset `x_i = shift * omega^i`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `shift.is_zero()`.
    #[track_caller]
    pub fn new_ntt(plan: NttPlan<F>, shift: Elem<F>, limits: Limits) -> Result<Self, Error> {
        Ok(Self {
            geometry: PreparedGeometry::from_ntt(plan, shift)?,
            limits,
        })
    }

    /// Coordinate points of the underlying evaluation domain.
    #[must_use]
    pub fn points(&self) -> &[Elem<F>] {
        self.geometry.points()
    }

    /// Allocate reusable scratch workspace sized for this interpolator.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        Workspace::new()
    }

    /// Compute checked resource estimates for `matrix` under `bounds`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::InsufficientInterpolationSpace`].
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows() != self.points().len()`.
    #[track_caller]
    pub fn resources(
        &self,
        matrix: MatrixView<'_, F>,
        bounds: InterpolationBounds,
    ) -> Result<Resources, Error> {
        assert_eq!(
            matrix.rows(),
            self.geometry.len(),
            "Interpolator::resources: matrix rows {} do not match domain length {}",
            matrix.rows(),
            self.geometry.len()
        );
        self.validate_request(matrix, bounds)
    }

    /// Interpolate a minimal weighted-degree nonzero `Q(X, Y)` satisfying `matrix` under `bounds`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientInterpolationSpace`], [`Error::ResourceLimit`],
    /// [`Error::ReserveFailed`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows() != self.points().len()`.
    #[track_caller]
    pub fn interpolate_into(
        &self,
        matrix: MatrixView<'_, F>,
        bounds: InterpolationBounds,
        workspace: &mut Workspace<F>,
        output: &mut BivariatePolynomial<F>,
    ) -> Result<Report, Error> {
        let route = select_general_route(GeneralCostKey {
            code_length: self.geometry.len(),
            y_degree: bounds.y_degree(),
            constraints: matrix.cost(),
            has_structured_domain: self.geometry.has_binary_cap() || self.geometry.is_ntt(),
            uniform_multiplicity: matrix.is_uniform(),
        });
        self.interpolate_with_route_into(matrix, bounds, workspace, output, route)
    }

    #[track_caller]
    pub(crate) fn interpolate_with_route_into(
        &self,
        matrix: MatrixView<'_, F>,
        bounds: InterpolationBounds,
        workspace: &mut Workspace<F>,
        output: &mut BivariatePolynomial<F>,
        route: InterpolationRoute,
    ) -> Result<Report, Error> {
        let n = self.geometry.len();
        assert_eq!(
            matrix.rows(),
            n,
            "Interpolator::interpolate_into: matrix rows {} do not match domain length {n}",
            matrix.rows()
        );
        let _resources = self.validate_request(matrix, bounds)?;

        let effective_route = match route {
            InterpolationRoute::Koetter | InterpolationRoute::Module => route,
            InterpolationRoute::UniformReencode | InterpolationRoute::FactoredKvReencode => {
                panic!(
                    "Interpolator only produces unshifted original-coordinate polynomials (Koetter or Module route)"
                );
            }
        };

        let weighted_degree = match effective_route {
            InterpolationRoute::Koetter => {
                if let Some(multiplicity) = matrix.is_uniform() {
                    fill_uniform_values(matrix, n, &mut workspace.uniform_values)?;
                    interpolate_koetter_uniform_into(
                        self.geometry.points(),
                        &workspace.uniform_values,
                        multiplicity,
                        bounds,
                        &mut workspace.koetter,
                        &mut workspace.row_bank,
                    )?
                } else {
                    interpolate_koetter_into(
                        self.geometry.points(),
                        matrix,
                        bounds,
                        &mut workspace.koetter,
                        &mut workspace.row_bank,
                    )?
                }
            }
            InterpolationRoute::Module => {
                if let Some(multiplicity) = matrix.is_uniform() {
                    fill_uniform_values(matrix, n, &mut workspace.uniform_values)?;
                    interpolate_uniform_module_into(
                        &self.geometry,
                        &mut workspace.geometry,
                        &workspace.uniform_values,
                        multiplicity,
                        bounds,
                        &mut workspace.module,
                        &mut workspace.row_bank,
                    )?
                } else {
                    interpolate_module_into(
                        &self.geometry,
                        &mut workspace.geometry,
                        matrix,
                        bounds,
                        &mut workspace.module,
                        &mut workspace.row_bank,
                    )?
                }
            }
            InterpolationRoute::UniformReencode | InterpolationRoute::FactoredKvReencode => {
                unreachable!("validated original-coordinate route above")
            }
        };

        debug_assert!(
            verify_hasse_rows(&workspace.row_bank, self.geometry.points(), matrix)
                .expect("verified interpolator domain and matrix geometry")
        );

        commit_bivariate(&workspace.row_bank, output)?;
        let y_deg = actual_y_degree(&workspace.row_bank).unwrap_or(0);
        Ok(Report::new(bounds, matrix.cost(), weighted_degree, y_deg))
    }

    fn validate_request(
        &self,
        matrix: MatrixView<'_, F>,
        bounds: InterpolationBounds,
    ) -> Result<Resources, Error> {
        let constraints = matrix.cost();
        let resources = validate_limits_and_resources(
            matrix.max_multiplicity(),
            bounds,
            constraints,
            F::BYTES,
            self.geometry.len(),
            self.limits,
        )?;
        if bounds.monomials() <= constraints {
            return Err(Error::InsufficientInterpolationSpace {
                monomials: bounds.monomials(),
                constraints,
            });
        }
        Ok(resources)
    }
}

fn fill_uniform_values<F: FieldBuffer>(
    matrix: MatrixView<'_, F>,
    n: usize,
    values: &mut Vec<Elem<F>>,
) -> Result<(), Error> {
    values.clear();
    if values.capacity() < n {
        let bytes = checked_mul(
            n,
            core::mem::size_of::<Elem<F>>(),
            "uniform interpolator values",
        )?;
        values
            .try_reserve_exact(n - values.capacity())
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    for row_idx in 0..n {
        let entry = matrix
            .row(row_idx)
            .and_then(|row| row.first())
            .expect("uniform matrix has one entry per coordinate");
        values.push(entry.symbol);
    }
    Ok(())
}

fn commit_bivariate<F: FieldBuffer>(
    rows: &[Polynomial<F>],
    output: &mut BivariatePolynomial<F>,
) -> Result<(), Error> {
    let can_reuse = output.y_coefficient_count() >= rows.len()
        && output
            .y_coefficients()
            .iter()
            .zip(rows.iter())
            .all(|(dst, src)| dst.retained_capacity_bytes() >= src.as_packed().len());
    if can_reuse {
        output.assign_y_coefficients_packed(rows.iter().map(Polynomial::as_packed))?;
    } else {
        let mut staged = BivariatePolynomial::zero();
        staged.assign_y_coefficients_packed(rows.iter().map(Polynomial::as_packed))?;
        *output = staged;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use butterfly_fft::ntt::NttPlan;
    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::{Goldilocks, Mersenne31};
    use fgf::{Elem, FieldElem, FiniteField};
    use poly_ring::eval::EvaluationDomain;

    use super::*;
    use crate::interpolation::Multiplicity;

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    #[test]
    fn interpolator_koetter_and_module_routes_satisfy_constraints_across_fields() {
        let domain = EvaluationDomain::<Gf8>::additive_subspace(8).expect("subspace");
        let limits = Limits::new(8, 16, 4096, 1_000_000, 4_000_000, 100_000, 32);
        let interp = Interpolator::new_binary(domain, limits).expect("interp");

        let mut offsets = vec![0usize];
        let mut entries = Vec::new();
        for i in 0..8usize {
            let s0 = Elem::<Gf8>::from_index((i as u128 * 7 + 1) % 256).unwrap();
            if i < 3 {
                let s1 = Elem::<Gf8>::from_index((i as u128 * 13 + 5) % 256).unwrap();
                let mut row = vec![
                    Multiplicity {
                        symbol: s0,
                        multiplicity: 2,
                    },
                    Multiplicity {
                        symbol: s1,
                        multiplicity: 1,
                    },
                ];
                row.sort_by_key(|m| m.symbol.to_index());
                entries.extend_from_slice(&row);
            } else {
                entries.push(Multiplicity {
                    symbol: s0,
                    multiplicity: 1,
                });
            }
            offsets.push(entries.len());
        }
        let view = MatrixView::<Gf8>::new(&offsets, &entries).expect("matrix view");
        let bounds = InterpolationBounds::for_cost(2, view.cost(), 8).expect("bounds");
        let res = interp.resources(view, bounds).expect("resources");
        assert_eq!(res.constraints(), view.cost());
        assert_eq!(res.max_candidates(), bounds.y_degree());

        let mut ws = interp.workspace().expect("ws");
        let mut q_k = BivariatePolynomial::zero();
        let mut q_m = BivariatePolynomial::zero();
        let rep_k = interp
            .interpolate_with_route_into(
                view,
                bounds,
                &mut ws,
                &mut q_k,
                InterpolationRoute::Koetter,
            )
            .expect("koetter");
        let rep_m = interp
            .interpolate_with_route_into(
                view,
                bounds,
                &mut ws,
                &mut q_m,
                InterpolationRoute::Module,
            )
            .expect("module");
        assert!(verify_hasse_rows(q_k.y_coefficients(), interp.points(), view).unwrap());
        assert!(verify_hasse_rows(q_m.y_coefficients(), interp.points(), view).unwrap());
        assert_eq!(rep_k.weighted_degree(), rep_m.weighted_degree());
        assert!(rep_k.weighted_degree() <= bounds.weighted_degree());

        // Insufficient space leaves pre-populated `output` completely unchanged.
        let prev = q_m.clone();
        let tiny_bounds = InterpolationBounds::new(2, 0, 1);
        let err = interp
            .interpolate_into(view, tiny_bounds, &mut ws, &mut q_m)
            .expect_err("insufficient space");
        assert!(matches!(err, Error::InsufficientInterpolationSpace { .. }));
        assert_eq!(q_m, prev);

        // Reuse warmed `output` via `interpolate_into` cleanly.
        let rep = interp
            .interpolate_into(view, bounds, &mut ws, &mut q_k)
            .expect("warmed interpolate_into");
        assert_eq!(rep.constraints(), view.cost());
        assert!(verify_hasse_rows(q_k.y_coefficients(), interp.points(), view).unwrap());
    }

    #[test]
    fn interpolator_supports_mersenne31_and_ntt_goldilocks() {
        let limits = Limits::new(8, 16, 4096, 1_000_000, 4_000_000, 100_000, 32);
        // Odd prime Mersenne31 + NTT Goldilocks
        let m_pts: Vec<_> = (0..6u32).map(Elem::<Mersenne31>::from_raw).collect();
        let m_dom = EvaluationDomain::<Mersenne31>::arbitrary(m_pts).unwrap();
        let m_interp = Interpolator::new(m_dom, limits).unwrap();
        let mut m_offsets = vec![0usize];
        let mut m_entries = Vec::new();
        for i in 0..6u32 {
            m_entries.push(Multiplicity {
                symbol: Elem::<Mersenne31>::from_raw(i * 3 + 1),
                multiplicity: 2,
            });
            m_offsets.push(m_entries.len());
        }
        let m_view = MatrixView::new(&m_offsets, &m_entries).unwrap();
        let m_bounds = InterpolationBounds::for_cost(1, m_view.cost(), 6).unwrap();
        let mut m_ws = m_interp.workspace().unwrap();
        let mut m_out = BivariatePolynomial::zero();
        m_interp
            .interpolate_with_route_into(
                m_view,
                m_bounds,
                &mut m_ws,
                &mut m_out,
                InterpolationRoute::Module,
            )
            .expect("uniform module path via interpolator");
        assert!(verify_hasse_rows(m_out.y_coefficients(), m_interp.points(), m_view).unwrap());

        let g_plan = NttPlan::<Goldilocks>::new(8);
        let g_interp =
            Interpolator::new_ntt(g_plan, Elem::<Goldilocks>::from_raw(5), limits).unwrap();
        let g_entries: Vec<_> = (0..8u64)
            .map(|i| Multiplicity {
                symbol: Elem::<Goldilocks>::from_raw(i + 1),
                multiplicity: 1,
            })
            .collect();
        let g_view =
            MatrixView::<Goldilocks>::new(&[0, 1, 2, 3, 4, 5, 6, 7, 8], &g_entries).unwrap();
        let g_bounds = InterpolationBounds::for_cost(2, g_view.cost(), 6).unwrap();
        let mut g_ws = g_interp.workspace().unwrap();
        let mut g_out = BivariatePolynomial::zero();
        g_interp
            .interpolate_into(g_view, g_bounds, &mut g_ws, &mut g_out)
            .expect("ntt interpolator");
        assert!(verify_hasse_rows(g_out.y_coefficients(), g_interp.points(), g_view).unwrap());
    }
}
