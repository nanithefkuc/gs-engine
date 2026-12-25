//! Unified Guruswami–Wang `(s + 1) x (s + 1)` shifted weak-Popov linear interpolation.
//!
//! Uses `polymat::PolynomialMatrix::reduce_weak_popov_scratch` on the lattice
//! `[M, 0..0; -R_0, 1..0; ...; -R_{s-1}, 0..1]` for both Folded Reed–Solomon
//! sliding windows and Univariate Multiplicity Hasse-jet confluent constraints,
//! retaining **all** reduced basis rows within the configured shifted-degree bound.

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::eval::{DomainScratch, EvaluationDomain, HermitePlan};
use poly_ring::poly::{Polynomial, binomial};
use polymat::{MatrixError, PolynomialMatrix, ReductionWorkspace};

use crate::error::Error;
use crate::geometry::{build_vanishing_with_multiplicity, checked_add, checked_mul};
use crate::params::{LinearLimits, LinearParams};

/// Telemetry returned by one call to [`LinearInterpolator::interpolate_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearReport {
    params: LinearParams,
    admissible_rows: usize,
    min_shifted_degree: usize,
    max_shifted_degree: usize,
}

impl LinearReport {
    pub(crate) const fn new(
        params: LinearParams,
        admissible_rows: usize,
        min_shifted_degree: usize,
        max_shifted_degree: usize,
    ) -> Self {
        Self {
            params,
            admissible_rows,
            min_shifted_degree,
            max_shifted_degree,
        }
    }

    /// Parameter tuple governing the interpolation call.
    #[must_use]
    pub const fn params(&self) -> LinearParams {
        self.params
    }

    /// Number of reduced weak-Popov basis rows satisfying `shifted_degree <= params.degree_bound()`.
    #[must_use]
    pub const fn admissible_rows(&self) -> usize {
        self.admissible_rows
    }

    /// Minimum shifted degree among retained admissible rows.
    #[must_use]
    pub const fn min_shifted_degree(&self) -> usize {
        self.min_shifted_degree
    }

    /// Maximum shifted degree among retained admissible rows.
    #[must_use]
    pub const fn max_shifted_degree(&self) -> usize {
        self.max_shifted_degree
    }
}

/// Collection of all admissible reduced linear-interpolation rows `[B, A_0, ..., A_{s-1}]`.
#[derive(Clone, Debug, Default)]
pub struct LinearInterpolant<F: FieldBuffer> {
    rows: Vec<Vec<Polynomial<F>>>,
    shifts: Vec<usize>,
    shifted_degrees: Vec<usize>,
    order: usize,
    degree_bound: usize,
}

impl<F: FieldBuffer> LinearInterpolant<F> {
    /// Construct an empty interpolant container.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rows: Vec::new(),
            shifts: Vec::new(),
            shifted_degrees: Vec::new(),
            order: 0,
            degree_bound: 0,
        }
    }

    /// Admissible reduced basis rows, each of length `order + 1` (`[B, A_0, ..., A_{s-1}]`).
    #[must_use]
    pub fn rows(&self) -> &[Vec<Polynomial<F>>] {
        &self.rows
    }

    /// Column shifts used during weak-Popov reduction.
    #[must_use]
    pub fn shifts(&self) -> &[usize] {
        &self.shifts
    }

    /// Shifted degree corresponding to each row in [`Self::rows`].
    #[must_use]
    pub fn shifted_degrees(&self) -> &[usize] {
        &self.shifted_degrees
    }

    /// Interpolation order `s`.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Shifted-degree ceiling `D`.
    #[must_use]
    pub const fn degree_bound(&self) -> usize {
        self.degree_bound
    }

    /// Number of retained admissible rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether no admissible rows are currently stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// Reusable workspace for [`LinearInterpolator`] calls.
#[derive(Debug)]
pub struct LinearWorkspace<F: FieldBuffer> {
    matrix: Option<PolynomialMatrix<F>>,
    reduction: ReductionWorkspace<F>,
    domain_scratch: DomainScratch<F>,
    shifts: Vec<usize>,
    values_buf: Vec<Elem<F>>,
    r_polys: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> LinearWorkspace<F> {
    pub(crate) fn new() -> Self {
        Self {
            matrix: None,
            reduction: ReductionWorkspace::new(),
            domain_scratch: DomainScratch::new(),
            shifts: Vec::new(),
            values_buf: Vec::new(),
            r_polys: Vec::new(),
        }
    }
}

#[derive(Debug)]
enum LinearKind<F: FieldBuffer> {
    FoldedRs {
        gamma: Elem<F>,
        domain: EvaluationDomain<F>,
    },
    Multiplicity {
        hermite: HermitePlan<F>,
    },
}

/// Prepared unified linear-algebraic interpolator backed by `polymat` weak-Popov reduction.
///
/// For Univariate Multiplicity codes, `LinearInterpolator` delegates univariate jet
/// reconstruction to [`poly_ring::eval::HermitePlan`], which allocates during setup and
/// interpolation calls (no steady-state zero-allocation guarantee for Hermite mode).
#[derive(Debug)]
pub struct LinearInterpolator<F: FieldBuffer> {
    anchors: Vec<Elem<F>>,
    vanishing: Polynomial<F>,
    params: LinearParams,
    limits: LinearLimits,
    kind: LinearKind<F>,
}

impl<F: FieldBuffer> LinearInterpolator<F> {
    /// Prepare a Folded Reed–Solomon linear interpolator over orbit `{gamma^r * anchors[i]}`.
    ///
    /// Enforces `ord(gamma) >= params.dimension()`, distinct orbit points, and rejects zero
    /// anchors when `params.block_size() >= 2`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`], [`Error::ResourceLimit`], [`Error::GeometryOverflow`],
    /// or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `anchors.len() != params.code_length()`.
    #[track_caller]
    pub fn new_folded_rs(
        anchors: Vec<Elem<F>>,
        gamma: Elem<F>,
        params: LinearParams,
        limits: LinearLimits,
    ) -> Result<Self, Error> {
        let code_len = params.code_length();
        assert_eq!(
            anchors.len(),
            code_len,
            "LinearInterpolator::new_folded_rs: anchors length {} does not match code length {code_len}",
            anchors.len()
        );
        let block_len = params.block_size();
        let dim_k = params.dimension();
        let order = params.order();
        let windows = params.windows_per_block();

        let gamma_powers = validate_folded_rs_orbits(&anchors, gamma, block_len, dim_k)?;
        check_interpolation_workspace_budget::<F>(params, limits)?;

        let window_count = checked_mul(code_len, windows, "folded-rs window points")?;
        let mut window_points = Vec::new();
        window_points
            .try_reserve_exact(window_count)
            .map_err(|_| Error::ReserveFailed {
                bytes: window_count.saturating_mul(core::mem::size_of::<Elem<F>>()),
            })?;
        for &alpha in &anchors {
            for &gp in &gamma_powers[..windows] {
                window_points.push(alpha.mul(gp));
            }
        }
        let domain = EvaluationDomain::arbitrary(window_points)?;
        let vanishing = domain.vanishing_polynomial()?;
        debug_assert_eq!(order + windows - 1, block_len);

        Ok(Self {
            anchors,
            vanishing,
            params,
            limits,
            kind: LinearKind::FoldedRs { gamma, domain },
        })
    }

    /// Prepare a Univariate Multiplicity confluent linear interpolator over distinct `anchors`.
    ///
    /// Delegates jet reconstruction to [`poly_ring::eval::HermitePlan`], which allocates during
    /// setup and interpolation calls.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`], [`Error::ResourceLimit`], [`Error::GeometryOverflow`],
    /// or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `anchors.len() != params.code_length()`.
    #[track_caller]
    pub fn new_multiplicity(
        anchors: Vec<Elem<F>>,
        params: LinearParams,
        limits: LinearLimits,
    ) -> Result<Self, Error> {
        let n = params.code_length();
        assert_eq!(
            anchors.len(),
            n,
            "LinearInterpolator::new_multiplicity: anchors length {} does not match code length {n}",
            anchors.len()
        );
        validate_distinct_anchors(&anchors)?;
        check_interpolation_workspace_budget::<F>(params, limits)?;

        let w = params.windows_per_block();
        let mults = vec![w; n];
        let hermite = HermitePlan::new(&anchors, &mults).map_err(|err| match err {
            poly_ring::HermiteError::DuplicatePoint(_) => Error::InvalidOrder {
                reason: "duplicate evaluation anchor point",
            },
            poly_ring::HermiteError::Allocation(alloc) => Error::from(alloc),
            _ => Error::InvalidOrder {
                reason: "invalid hermite plan parameters",
            },
        })?;
        let vanishing = build_vanishing_with_multiplicity(&anchors, w)?;

        Ok(Self {
            anchors,
            vanishing,
            params,
            limits,
            kind: LinearKind::Multiplicity { hermite },
        })
    }

    /// Configured linear-algebraic parameters.
    #[must_use]
    pub const fn params(&self) -> LinearParams {
        self.params
    }

    /// Configured resource limits.
    #[must_use]
    pub const fn limits(&self) -> LinearLimits {
        self.limits
    }

    /// Evaluation anchor points `alpha_0, ..., alpha_{N-1}`.
    #[must_use]
    pub fn anchors(&self) -> &[Elem<F>] {
        &self.anchors
    }

    /// Dilation generator `gamma` for Folded RS, or `None` for Multiplicity codes.
    #[must_use]
    pub const fn gamma(&self) -> Option<Elem<F>> {
        match &self.kind {
            LinearKind::FoldedRs { gamma, .. } => Some(*gamma),
            LinearKind::Multiplicity { .. } => None,
        }
    }

    /// Allocate a reusable [`LinearWorkspace`].
    ///
    /// # Errors
    ///
    /// Reserved for future fallible workspace preallocation extensions.
    #[allow(clippy::unnecessary_wraps)]
    pub fn workspace(&self) -> Result<LinearWorkspace<F>, Error> {
        Ok(LinearWorkspace::new())
    }

    /// Allocate an empty [`LinearInterpolant`].
    #[must_use]
    pub const fn interpolant(&self) -> LinearInterpolant<F> {
        LinearInterpolant::new()
    }

    /// Interpolate all admissible reduced basis rows for `received_blocks` into `output`.
    ///
    /// `received_blocks` has length `N * m`, ordered block-major (`received_blocks[i * m + r]`).
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientInterpolationSpace`], [`Error::ResourceLimit`],
    /// [`Error::GeometryOverflow`], or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `received_blocks.len() != params.total_symbols()`.
    #[track_caller]
    pub fn interpolate_into(
        &self,
        received_blocks: &[Elem<F>],
        workspace: &mut LinearWorkspace<F>,
        output: &mut LinearInterpolant<F>,
    ) -> Result<LinearReport, Error> {
        let n = self.params.code_length();
        let m = self.params.block_size();
        let s = self.params.order();
        let w = self.params.windows_per_block();
        let total = self.params.total_symbols();
        assert_eq!(
            received_blocks.len(),
            total,
            "LinearInterpolator::interpolate_into: received length {} does not match n*m={total}",
            received_blocks.len()
        );

        let dim = checked_add(s, 1, "linear module dimension")?;
        self.params.fill_shifts(&mut workspace.shifts)?;
        ensure_poly_vec(&mut workspace.r_polys, s, "linear R interpolants")?;
        ensure_elem_vec(
            &mut workspace.values_buf,
            n * w,
            "linear interpolation values",
        )?;

        match &self.kind {
            LinearKind::FoldedRs { domain, .. } => {
                for j in 0..s {
                    for i in 0..n {
                        for t in 0..w {
                            workspace.values_buf[i * w + t] = received_blocks[i * m + t + j];
                        }
                    }
                    domain.interpolate_into(
                        &workspace.values_buf[..n * w],
                        &mut workspace.domain_scratch,
                        &mut workspace.r_polys[j],
                    )?;
                }
            }
            LinearKind::Multiplicity { hermite } => {
                for j in 0..s {
                    for u in 0..w {
                        let scale = binomial::<F>(u + j, j);
                        for i in 0..n {
                            workspace.values_buf[i * w + u] =
                                scale.mul(received_blocks[i * m + u + j]);
                        }
                    }
                    let poly = hermite.interpolate(&workspace.values_buf[..n * w])?;
                    workspace.r_polys[j].assign_packed(poly.as_packed())?;
                }
            }
        }

        let matrix = prepare_matrix(&mut workspace.matrix, dim)?;
        matrix
            .assign_entry(0, 0, &self.vanishing)
            .map_err(|e| map_matrix_error::<F>(&e))?;
        let one = Polynomial::<F>::one()?;
        for (j, r_poly) in workspace.r_polys.iter_mut().enumerate().take(s) {
            r_poly.negate_assign();
            if !r_poly.is_zero() {
                matrix
                    .assign_entry(j + 1, 0, r_poly)
                    .map_err(|e| map_matrix_error::<F>(&e))?;
            }
            matrix
                .assign_entry(j + 1, j + 1, &one)
                .map_err(|e| map_matrix_error::<F>(&e))?;
        }

        // Check shifted-degree overflow prior to polymat weak-Popov reduction.
        for r in 0..dim {
            let row = matrix.row(r).expect("valid row index");
            for (c, entry) in row.iter().enumerate() {
                if let Some(deg) = entry.degree() {
                    checked_add(deg, workspace.shifts[c], "linear shifted degree")?;
                }
            }
        }

        matrix
            .reduce_weak_popov_scratch(&workspace.shifts, &mut workspace.reduction)
            .map_err(|e| map_matrix_error::<F>(&e))?;

        let (rows, shifted_degrees) =
            collect_admissible_rows(matrix, &workspace.shifts, self.params)?;
        let min_shifted = shifted_degrees[0];
        let max_shifted = shifted_degrees[shifted_degrees.len() - 1];
        let admissible_rows = rows.len();

        output.rows = rows;
        output.shifted_degrees = shifted_degrees;
        output.shifts.clear();
        output.shifts.extend_from_slice(&workspace.shifts);
        output.order = s;
        output.degree_bound = self.params.degree_bound();

        Ok(LinearReport::new(
            self.params,
            admissible_rows,
            min_shifted,
            max_shifted,
        ))
    }
}

type AdmissibleRows<F> = (Vec<Vec<Polynomial<F>>>, Vec<usize>);

fn collect_admissible_rows<F: FieldBuffer>(
    matrix: &PolynomialMatrix<F>,
    shifts: &[usize],
    params: LinearParams,
) -> Result<AdmissibleRows<F>, Error> {
    let dim = shifts.len();
    let degree_bound = params.degree_bound();
    let mut staged: Vec<(usize, usize, Vec<Polynomial<F>>)> = Vec::new();
    for r in 0..dim {
        let row = matrix.row(r).expect("valid row index");
        let mut lead: Option<(usize, usize)> = None;
        for (c, entry) in row.iter().enumerate() {
            let Some(deg) = entry.degree() else {
                continue;
            };
            let shifted = checked_add(deg, shifts[c], "linear shifted degree")?;
            if lead.is_none_or(|(bd, bc)| (shifted, c) > (bd, bc)) {
                lead = Some((shifted, c));
            }
        }
        let Some((shifted_deg, lead_col)) = lead else {
            continue;
        };
        if shifted_deg > degree_bound {
            continue;
        }
        let mut copied = Vec::new();
        copied
            .try_reserve_exact(dim)
            .map_err(|_| Error::ReserveFailed {
                bytes: dim.saturating_mul(core::mem::size_of::<Polynomial<F>>()),
            })?;
        for entry in row {
            let mut poly = Polynomial::<F>::zero();
            poly.assign_packed(entry.as_packed())?;
            copied.push(poly);
        }
        staged.push((shifted_deg, lead_col, copied));
    }

    if staged.is_empty() {
        let monomials = crate::params::row_monomials(
            degree_bound,
            params.dimension(),
            params.order(),
            params.uses_hasse_shifts(),
        )?;
        return Err(Error::InsufficientInterpolationSpace {
            monomials,
            constraints: params.constraints(),
        });
    }

    staged.sort_unstable_by_key(|(sdeg, lcol, _)| (*sdeg, *lcol));
    let mut rows = Vec::with_capacity(staged.len());
    let mut shifted_degrees = Vec::with_capacity(staged.len());
    for (sdeg, _, poly_row) in staged {
        shifted_degrees.push(sdeg);
        rows.push(poly_row);
    }
    Ok((rows, shifted_degrees))
}

pub(crate) fn validate_folded_rs_orbits<F: FieldBuffer>(
    anchors: &[Elem<F>],
    gamma: Elem<F>,
    folding: usize,
    dimension: usize,
) -> Result<Vec<Elem<F>>, Error> {
    if gamma.is_zero() {
        return Err(Error::InvalidOrder {
            reason: "dilation generator gamma must be nonzero",
        });
    }
    let mut pow = gamma;
    for _ in 1..dimension {
        if pow.is_one() {
            return Err(Error::InvalidOrder {
                reason: "multiplicative order of gamma must be at least dimension k",
            });
        }
        pow = pow.mul(gamma);
    }
    if folding >= 2 && anchors.iter().any(|alpha| alpha.is_zero()) {
        return Err(Error::InvalidOrder {
            reason: "zero anchor point is forbidden when folding >= 2",
        });
    }
    validate_distinct_anchors(anchors)?;

    let mut gamma_powers = Vec::new();
    gamma_powers
        .try_reserve_exact(folding)
        .map_err(|_| Error::ReserveFailed {
            bytes: folding.saturating_mul(core::mem::size_of::<Elem<F>>()),
        })?;
    let mut cur = Elem::<F>::ONE;
    for _ in 0..folding {
        gamma_powers.push(cur);
        cur = cur.mul(gamma);
    }

    let orbit_len = checked_mul(anchors.len(), folding, "folded-rs orbit points")?;
    let mut seen = Vec::new();
    seen.try_reserve_exact(orbit_len)
        .map_err(|_| Error::ReserveFailed {
            bytes: orbit_len.saturating_mul(core::mem::size_of::<u128>()),
        })?;
    for &alpha in anchors {
        for &gp in &gamma_powers {
            seen.push(alpha.mul(gp).to_index());
        }
    }
    seen.sort_unstable();
    if seen.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(Error::InvalidOrder {
            reason: "folded evaluation orbit points must be pairwise distinct",
        });
    }
    Ok(gamma_powers)
}

pub(crate) fn validate_distinct_anchors<F: FieldBuffer>(anchors: &[Elem<F>]) -> Result<(), Error> {
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(anchors.len())
        .map_err(|_| Error::ReserveFailed {
            bytes: anchors.len().saturating_mul(core::mem::size_of::<u128>()),
        })?;
    for &alpha in anchors {
        indices.push(alpha.to_index());
    }
    indices.sort_unstable();
    if indices.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(Error::InvalidOrder {
            reason: "duplicate evaluation anchor point",
        });
    }
    Ok(())
}

fn check_interpolation_workspace_budget<F: FieldBuffer>(
    params: LinearParams,
    limits: LinearLimits,
) -> Result<(), Error> {
    let dim = checked_add(params.order(), 1, "linear module dimension")?;
    let mat_entries = checked_mul(dim, dim, "linear workspace bytes")?;
    let poly_len = checked_add(params.constraints(), 1, "linear workspace bytes")?;
    let poly_bytes = checked_mul(poly_len, F::BYTES, "linear workspace bytes")?;
    let required = checked_mul(mat_entries, poly_bytes, "linear workspace bytes")?;
    if required > limits.max_workspace_bytes() {
        return Err(Error::ResourceLimit {
            resource: "workspace_bytes",
            required,
            limit: limits.max_workspace_bytes(),
        });
    }
    Ok(())
}

#[inline]
fn map_matrix_error<F: FieldBuffer>(error: &MatrixError) -> Error {
    Error::from_matrix_error(error, F::BYTES, core::mem::size_of::<Polynomial<F>>())
}

fn prepare_matrix<F: FieldBuffer>(
    slot: &mut Option<PolynomialMatrix<F>>,
    dim: usize,
) -> Result<&mut PolynomialMatrix<F>, Error> {
    let needs_alloc = match slot {
        Some(mat) => mat.shape() != (dim, dim),
        None => true,
    };
    if needs_alloc {
        let fresh = PolynomialMatrix::zeros(dim, dim).map_err(|e| map_matrix_error::<F>(&e))?;
        *slot = Some(fresh);
    } else if let Some(mat) = slot.as_mut() {
        mat.clear_entries();
    }
    Ok(slot.as_mut().expect("linear module matrix initialized"))
}

fn ensure_poly_vec<F: FieldBuffer>(
    vec: &mut Vec<Polynomial<F>>,
    needed: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if vec.len() < needed {
        let extra = needed - vec.len();
        let bytes = checked_mul(needed, core::mem::size_of::<Polynomial<F>>(), resource)?;
        vec.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
        vec.resize_with(needed, Polynomial::zero);
    }
    for poly in &mut vec[..needed] {
        poly.set_zero();
    }
    Ok(())
}

fn ensure_elem_vec<F: FieldBuffer>(
    vec: &mut Vec<Elem<F>>,
    needed: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if vec.len() < needed {
        let extra = needed - vec.len();
        let bytes = checked_mul(needed, core::mem::size_of::<Elem<F>>(), resource)?;
        vec.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
        vec.resize(needed, Elem::<F>::ZERO);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::FiniteField;

    type F17 = FiniteField<17, 1>;

    #[test]
    fn map_matrix_error_translates_capacity_failures() {
        let err = MatrixError::AllocationFailed { entries: 4 };
        let mapped = map_matrix_error::<F17>(&err);
        assert!(matches!(mapped, Error::ReserveFailed { .. }));
    }

    #[test]
    fn validate_folded_rs_orbits_and_distinct_anchors_reject_invalid_inputs() {
        let zero = Elem::<F17>::ZERO;
        let one = Elem::<F17>::ONE;
        let gamma = Elem::<F17>::from_index(3).unwrap();

        assert!(matches!(
            validate_folded_rs_orbits::<F17>(&[one], zero, 2, 2),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            validate_folded_rs_orbits::<F17>(&[one], one, 2, 3),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            validate_folded_rs_orbits::<F17>(&[zero, one], gamma, 2, 2),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            validate_folded_rs_orbits::<F17>(&[one, gamma], gamma, 2, 2),
            Err(Error::InvalidOrder { .. })
        ));
        assert!(matches!(
            validate_distinct_anchors::<F17>(&[one, one]),
            Err(Error::InvalidOrder { .. })
        ));
    }
}
