//! Guruswami–Wang linear-algebraic list decoders: Folded RS ([`DilationDecoder`])
//! and Univariate Multiplicity ([`DifferentialDecoder`]).
//!
//! Both decoders collect **all** admissible reduced basis rows from
//! [`crate::interpolation::LinearInterpolator`], intersect their full linear
//! equation systems (including singular pivots, coupled constraints, and
//! trailing degrees `>= k`) over `gfm::dense::Ple`, and either enumerate the
//! entire affine subspace or report [`EnumerationStatus::SubspaceOnly`] /
//! [`EnumerationStatus::Truncated`] honestly without silent truncation.

use alloc::vec;
use alloc::vec::Vec;

use fgf::prime::PrimeIdentity;
use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::{Matrix, Ple, SolveScratch};
use poly_ring::poly::{Polynomial, binomial};

use crate::error::Error;
use crate::geometry::{checked_add, checked_mul};
use crate::gs::{CandidateOrder, Selection};
use crate::interpolation::{
    LinearInterpolant, LinearInterpolator, LinearWorkspace, validate_distinct_anchors,
    validate_folded_rs_orbits,
};
use crate::list::{AffineSubspace, CandidateList, EnumerationStatus};
use crate::params::{LinearLimits, LinearParams};

/// Telemetry returned by one [`DilationDecoder`] or [`DifferentialDecoder`] decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearReport {
    params: LinearParams,
    subspace_dimension: Option<usize>,
    status: EnumerationStatus,
    admissible_rows: usize,
    enumerated: usize,
    candidates: usize,
    min_shifted_degree: usize,
    max_shifted_degree: usize,
}

impl LinearReport {
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn new(
        params: LinearParams,
        subspace_dimension: Option<usize>,
        status: EnumerationStatus,
        admissible_rows: usize,
        enumerated: usize,
        candidates: usize,
        min_shifted_degree: usize,
        max_shifted_degree: usize,
    ) -> Self {
        Self {
            params,
            subspace_dimension,
            status,
            admissible_rows,
            enumerated,
            candidates,
            min_shifted_degree,
            max_shifted_degree,
        }
    }

    /// Parameter tuple governing the decode call.
    #[must_use]
    pub const fn params(&self) -> LinearParams {
        self.params
    }

    /// Affine dimension of the intersected solution subspace (`None` if empty/inconsistent).
    #[must_use]
    pub const fn subspace_dimension(&self) -> Option<usize> {
        self.subspace_dimension
    }

    /// Whether enumeration completed, stopped at a caller cap, or skipped oversized subspaces.
    #[must_use]
    pub const fn status(&self) -> EnumerationStatus {
        self.status
    }

    /// Count of reduced weak-Popov basis rows intersected.
    #[must_use]
    pub const fn admissible_rows(&self) -> usize {
        self.admissible_rows
    }

    /// Count of affine-subspace polynomials evaluated against the received blocks.
    #[must_use]
    pub const fn enumerated(&self) -> usize {
        self.enumerated
    }

    /// Count of accepted candidates written to [`CandidateList`].
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.candidates
    }

    /// Minimum shifted degree among admissible reduced rows.
    #[must_use]
    pub const fn min_shifted_degree(&self) -> usize {
        self.min_shifted_degree
    }

    /// Maximum shifted degree among admissible reduced rows.
    #[must_use]
    pub const fn max_shifted_degree(&self) -> usize {
        self.max_shifted_degree
    }
}

/// Folded Reed–Solomon Guruswami–Wang linear-algebraic list decoder (characteristic-free).
///
/// Guarantees affine subspace dimension `<= order - 1` in every characteristic provided
/// `ord(gamma) >= dimension` and all orbit points `{gamma^r * anchors[i]}` are distinct.
#[derive(Debug)]
pub struct DilationDecoder<F: FieldBuffer> {
    interpolator: LinearInterpolator<F>,
    gamma: Elem<F>,
    gamma_powers: Vec<Elem<F>>,
    selection: Selection,
    order: CandidateOrder,
}

impl<F: FieldBuffer> DilationDecoder<F> {
    /// Construct a Folded RS linear-algebraic decoder.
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
    pub fn new(
        anchors: Vec<Elem<F>>,
        gamma: Elem<F>,
        params: LinearParams,
        limits: LinearLimits,
    ) -> Result<Self, Error> {
        let gamma_powers =
            validate_folded_rs_orbits(&anchors, gamma, params.block_size(), params.dimension())?;
        let interpolator = LinearInterpolator::new_folded_rs(anchors, gamma, params, limits)?;
        Ok(Self {
            interpolator,
            gamma,
            gamma_powers,
            selection: Selection::default(),
            order: CandidateOrder::default(),
        })
    }

    /// Override candidate filtering policy ([`Selection`]).
    #[must_use]
    pub const fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    /// Override emitted candidate sort order ([`CandidateOrder`]).
    #[must_use]
    pub const fn with_candidate_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        self
    }

    /// Configured linear-algebraic parameters.
    #[must_use]
    pub const fn params(&self) -> LinearParams {
        self.interpolator.params()
    }

    /// Configured resource limits.
    #[must_use]
    pub const fn limits(&self) -> LinearLimits {
        self.interpolator.limits()
    }

    /// Anchor points `alpha_0, ..., alpha_{N-1}`.
    #[must_use]
    pub fn anchors(&self) -> &[Elem<F>] {
        self.interpolator.anchors()
    }

    /// Dilation generator `gamma`.
    #[must_use]
    pub const fn gamma(&self) -> Elem<F> {
        self.gamma
    }

    /// Allocate a reusable [`LinearWorkspace`].
    ///
    /// # Errors
    ///
    /// Reserved for future fallible extensions.
    pub fn workspace(&self) -> Result<LinearWorkspace<F>, Error> {
        self.interpolator.workspace()
    }

    /// Allocate a reusable [`CandidateList`] sized for one candidate degree `< k`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        CandidateList::with_capacity(
            self.limits().max_candidates().min(64),
            self.params().dimension(),
        )
    }

    /// Decode `received_blocks` (length `N * m`, block-major) into `subspace` and `output`.
    ///
    /// Leaves `subspace` and `output` unchanged on error.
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
    pub fn decode_into(
        &self,
        received_blocks: &[Elem<F>],
        workspace: &mut LinearWorkspace<F>,
        subspace: &mut AffineSubspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<LinearReport, Error> {
        let params = self.params();
        let limits = self.limits();
        let mut interpolant = LinearInterpolant::new();
        let interp_report =
            self.interpolator
                .interpolate_into(received_blocks, workspace, &mut interpolant)?;
        let solved = solve_folded_rs_rows(
            interpolant.rows(),
            self.gamma,
            params.dimension(),
            params.order(),
            limits,
        )?;
        finish_decode(
            params,
            limits,
            interp_report.admissible_rows(),
            interp_report.min_shifted_degree(),
            interp_report.max_shifted_degree(),
            solved,
            self.selection,
            self.order,
            subspace,
            output,
            |cand| self.block_distance(cand, received_blocks),
        )
    }

    /// Enumerate up to `max_enumerate` elements of `subspace` against `received_blocks`.
    ///
    /// Returns [`EnumerationStatus::Truncated`] when `max_enumerate` is smaller than the
    /// subspace cardinality, and [`EnumerationStatus::Complete`] otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `received_blocks.len() != params.total_symbols()`.
    #[track_caller]
    pub fn enumerate_into(
        &self,
        subspace: &AffineSubspace<F>,
        received_blocks: &[Elem<F>],
        max_enumerate: usize,
        output: &mut CandidateList<F>,
    ) -> Result<(EnumerationStatus, usize), Error> {
        assert_eq!(
            received_blocks.len(),
            self.params().total_symbols(),
            "DilationDecoder::enumerate_into: received length mismatch"
        );
        enumerate_bounded_into(
            subspace,
            self.params().radius(),
            max_enumerate,
            self.selection,
            self.order,
            output,
            |cand| self.block_distance(cand, received_blocks),
        )
    }

    fn block_distance(&self, candidate: &Polynomial<F>, received_blocks: &[Elem<F>]) -> usize {
        let m = self.params().block_size();
        let mut distance = 0usize;
        for (i, &alpha) in self.anchors().iter().enumerate() {
            let block = &received_blocks[i * m..(i + 1) * m];
            let agrees = self
                .gamma_powers
                .iter()
                .zip(block.iter())
                .all(|(&gp, &sym)| candidate.evaluate(alpha.mul(gp)) == sym);
            if !agrees {
                distance += 1;
            }
        }
        distance
    }
}

/// Univariate Multiplicity Guruswami–Wang linear-algebraic list decoder.
///
/// - [`Self::new_certified`] enforces `F::CHARACTERISTIC >= dimension` (when `order >= 2`)
///   and `1 <= order <= min(multiplicity, dimension)`, guaranteeing subspace dimension `<= order - 1`.
/// - [`Self::new_best_effort`] works in every characteristic, intersects all admissible reduced
///   rows, and honestly reports the exact subspace dimension and [`EnumerationStatus`].
///
/// Delegates jet interpolation to [`poly_ring::eval::HermitePlan`], which allocates during
/// setup and decode calls (`A4`).
#[derive(Debug)]
pub struct DifferentialDecoder<F: FieldBuffer> {
    interpolator: LinearInterpolator<F>,
    certified: bool,
    selection: Selection,
    order: CandidateOrder,
}

impl<F: FieldBuffer> DifferentialDecoder<F> {
    /// Construct a certified-capacity Univariate Multiplicity linear decoder.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidOrder`] if `order == 0` or `order > min(multiplicity, dimension)`,
    /// [`Error::SmallCharacteristic`] if `order >= 2` and `F::CHARACTERISTIC < dimension`,
    /// or resource/allocation errors.
    ///
    /// # Panics
    ///
    /// Panics if `anchors.len() != params.code_length()`.
    #[track_caller]
    pub fn new_certified(
        anchors: Vec<Elem<F>>,
        params: LinearParams,
        limits: LinearLimits,
    ) -> Result<Self, Error> {
        let s = params.order();
        let m = params.block_size();
        let k = params.dimension();
        if s == 0 || s > m.min(k) {
            return Err(Error::InvalidOrder {
                reason: "certified differential decoding requires 1 <= order <= min(multiplicity, dimension)",
            });
        }
        let characteristic = u128::from(F::Characteristic::CHARACTERISTIC);
        if s >= 2 && characteristic < k as u128 {
            return Err(Error::SmallCharacteristic {
                characteristic,
                dimension: k,
                order: s,
            });
        }
        validate_distinct_anchors(&anchors)?;
        let interpolator = LinearInterpolator::new_multiplicity(anchors, params, limits)?;
        Ok(Self {
            interpolator,
            certified: true,
            selection: Selection::default(),
            order: CandidateOrder::default(),
        })
    }

    /// Construct an instance-certified Univariate Multiplicity decoder valid in every characteristic.
    ///
    /// Does not enforce the characteristic bound; instead returns the exact intersected
    /// [`AffineSubspace`] and an honest [`EnumerationStatus`].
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
    pub fn new_best_effort(
        anchors: Vec<Elem<F>>,
        params: LinearParams,
        limits: LinearLimits,
    ) -> Result<Self, Error> {
        validate_distinct_anchors(&anchors)?;
        let interpolator = LinearInterpolator::new_multiplicity(anchors, params, limits)?;
        Ok(Self {
            interpolator,
            certified: false,
            selection: Selection::default(),
            order: CandidateOrder::default(),
        })
    }

    /// Whether this decoder enforces the certified characteristic bound `char(F) >= k`.
    #[must_use]
    pub const fn is_certified(&self) -> bool {
        self.certified
    }

    /// Override candidate filtering policy ([`Selection`]).
    #[must_use]
    pub const fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    /// Override emitted candidate sort order ([`CandidateOrder`]).
    #[must_use]
    pub const fn with_candidate_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        self
    }

    /// Configured linear-algebraic parameters.
    #[must_use]
    pub const fn params(&self) -> LinearParams {
        self.interpolator.params()
    }

    /// Configured resource limits.
    #[must_use]
    pub const fn limits(&self) -> LinearLimits {
        self.interpolator.limits()
    }

    /// Anchor points `alpha_0, ..., alpha_{N-1}`.
    #[must_use]
    pub fn anchors(&self) -> &[Elem<F>] {
        self.interpolator.anchors()
    }

    /// Allocate a reusable [`LinearWorkspace`].
    ///
    /// # Errors
    ///
    /// Reserved for future fallible extensions.
    pub fn workspace(&self) -> Result<LinearWorkspace<F>, Error> {
        self.interpolator.workspace()
    }

    /// Allocate a reusable [`CandidateList`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        CandidateList::with_capacity(
            self.limits().max_candidates().min(64),
            self.params().dimension(),
        )
    }

    /// Decode `received_blocks` (length `N * m`, block-major Hasse jets) into `subspace` and `output`.
    ///
    /// Leaves `subspace` and `output` unchanged on error.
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
    pub fn decode_into(
        &self,
        received_blocks: &[Elem<F>],
        workspace: &mut LinearWorkspace<F>,
        subspace: &mut AffineSubspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<LinearReport, Error> {
        let params = self.params();
        let limits = self.limits();
        let mut interpolant = LinearInterpolant::new();
        let interp_report =
            self.interpolator
                .interpolate_into(received_blocks, workspace, &mut interpolant)?;
        let solved = solve_differential_rows(
            interpolant.rows(),
            params.dimension(),
            params.order(),
            limits,
        )?;
        finish_decode(
            params,
            limits,
            interp_report.admissible_rows(),
            interp_report.min_shifted_degree(),
            interp_report.max_shifted_degree(),
            solved,
            self.selection,
            self.order,
            subspace,
            output,
            |cand| self.block_distance(cand, received_blocks),
        )
    }

    /// Enumerate up to `max_enumerate` elements of `subspace` against `received_blocks`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `received_blocks.len() != params.total_symbols()`.
    #[track_caller]
    pub fn enumerate_into(
        &self,
        subspace: &AffineSubspace<F>,
        received_blocks: &[Elem<F>],
        max_enumerate: usize,
        output: &mut CandidateList<F>,
    ) -> Result<(EnumerationStatus, usize), Error> {
        assert_eq!(
            received_blocks.len(),
            self.params().total_symbols(),
            "DifferentialDecoder::enumerate_into: received length mismatch"
        );
        enumerate_bounded_into(
            subspace,
            self.params().radius(),
            max_enumerate,
            self.selection,
            self.order,
            output,
            |cand| self.block_distance(cand, received_blocks),
        )
    }

    fn block_distance(&self, candidate: &Polynomial<F>, received_blocks: &[Elem<F>]) -> usize {
        let m = self.params().block_size();
        let mut distance = 0usize;
        for (i, &alpha) in self.anchors().iter().enumerate() {
            let block = &received_blocks[i * m..(i + 1) * m];
            let agrees = (0..m).all(|u| candidate.evaluate_hasse(alpha, u) == block[u]);
            if !agrees {
                distance += 1;
            }
        }
        distance
    }
}

enum SolvedSpace<F: FieldBuffer> {
    Empty,
    NonEmpty {
        origin: Polynomial<F>,
        basis: Vec<Polynomial<F>>,
    },
}

struct PreparedRow<F: FieldBuffer> {
    b_prime: Polynomial<F>,
    a_primes: Vec<Polynomial<F>>,
    max_deg: usize,
}

fn prepare_common_x_rows<F: FieldBuffer>(
    rows: &[Vec<Polynomial<F>>],
    k: usize,
    s: usize,
    degree_offset: impl Fn(usize) -> Option<usize>,
) -> Result<Option<Vec<PreparedRow<F>>>, Error> {
    let mut prepared = Vec::new();
    for row in rows {
        debug_assert_eq!(row.len(), s + 1);
        let b = &row[0];
        let a_slice = &row[1..=s];
        let min_val = a_slice.iter().filter_map(Polynomial::x_valuation).min();
        let Some(v) = min_val else {
            // Degenerate row with all A_j == 0: if B != 0 the identity B(X) == 0 has no solution.
            if !b.is_zero() {
                return Ok(None);
            }
            continue;
        };
        // X^v divides every A_j(X) * (op_j f)(X), so X^v must divide B(X).
        if let Some(b_val) = b.x_valuation()
            && b_val < v
        {
            return Ok(None);
        }
        let b_prime = shift_down_x(b, v)?;
        let mut a_primes = Vec::with_capacity(s);
        let mut max_deg = b_prime.degree().unwrap_or(0);
        for (j, a_poly) in a_slice.iter().enumerate() {
            let shifted = shift_down_x(a_poly, v)?;
            if let (Some(a_deg), Some(f_deg)) = (shifted.degree(), degree_offset(j)) {
                let row_max = checked_add(a_deg, f_deg, "linear equation degree")?;
                max_deg = max_deg.max(row_max);
            }
            a_primes.push(shifted);
        }
        let _ = k;
        prepared.push(PreparedRow {
            b_prime,
            a_primes,
            max_deg,
        });
    }
    Ok(Some(prepared))
}

fn solve_folded_rs_rows<F: FieldBuffer>(
    rows: &[Vec<Polynomial<F>>],
    gamma: Elem<F>,
    k: usize,
    s: usize,
    limits: LinearLimits,
) -> Result<SolvedSpace<F>, Error> {
    let Some(prepared) = prepare_common_x_rows(rows, k, s, |_| Some(k - 1))? else {
        return Ok(SolvedSpace::Empty);
    };
    if prepared.is_empty() {
        return full_space_solution(k, limits);
    }

    let mut total_eqs = 0usize;
    for p in &prepared {
        let count = checked_add(p.max_deg, 1, "linear equation count")?;
        total_eqs = checked_add(total_eqs, count, "linear equation count")?;
    }
    check_solver_budget::<F>(total_eqs, k, limits)?;

    // Precompute gamma^{j * r} for j in 0..s, r in 0..k.
    let mut g_pow_r = Vec::with_capacity(k);
    let mut cur_r = Elem::<F>::ONE;
    for _ in 0..k {
        g_pow_r.push(cur_r);
        cur_r = cur_r.mul(gamma);
    }
    let mut g_jr = vec![Elem::<F>::ONE; s * k];
    for r in 0..k {
        let base = g_pow_r[r];
        let mut p = Elem::<F>::ONE;
        for j in 0..s {
            g_jr[j * k + r] = p;
            p = p.mul(base);
        }
    }

    let mut mat = Matrix::<F>::zeros(total_eqs, k)
        .map_err(|e| Error::from_gfm_capacity(e, "linear solver matrix"))?;
    let mut rhs = Matrix::<F>::zeros(total_eqs, 1)
        .map_err(|e| Error::from_gfm_capacity(e, "linear solver rhs"))?;

    let mut eq_row = 0usize;
    for p in &prepared {
        for t in 0..=p.max_deg {
            rhs.set(eq_row, 0, p.b_prime.coefficient(t).neg());
            let r_limit = t.min(k - 1);
            for r in 0..=r_limit {
                let a_deg = t - r;
                let mut entry = Elem::<F>::ZERO;
                for (j, a_poly) in p.a_primes.iter().enumerate() {
                    let a_coeff = a_poly.coefficient(a_deg);
                    if !a_coeff.is_zero() {
                        entry = entry.add(a_coeff.mul(g_jr[j * k + r]));
                    }
                }
                if !entry.is_zero() {
                    mat.set(eq_row, r, entry);
                }
            }
            eq_row += 1;
        }
    }
    solve_ple_system(mat, &rhs, k, limits)
}

fn solve_differential_rows<F: FieldBuffer>(
    rows: &[Vec<Polynomial<F>>],
    k: usize,
    s: usize,
    limits: LinearLimits,
) -> Result<SolvedSpace<F>, Error> {
    let Some(prepared) = prepare_common_x_rows(rows, k, s, |j| (k > j).then_some(k - 1 - j))?
    else {
        return Ok(SolvedSpace::Empty);
    };
    if prepared.is_empty() {
        return full_space_solution(k, limits);
    }

    let mut total_eqs = 0usize;
    for p in &prepared {
        let count = checked_add(p.max_deg, 1, "linear equation count")?;
        total_eqs = checked_add(total_eqs, count, "linear equation count")?;
    }
    check_solver_budget::<F>(total_eqs, k, limits)?;

    let mut mat = Matrix::<F>::zeros(total_eqs, k)
        .map_err(|e| Error::from_gfm_capacity(e, "linear solver matrix"))?;
    let mut rhs = Matrix::<F>::zeros(total_eqs, 1)
        .map_err(|e| Error::from_gfm_capacity(e, "linear solver rhs"))?;

    let mut eq_row = 0usize;
    for p in &prepared {
        for t in 0..=p.max_deg {
            rhs.set(eq_row, 0, p.b_prime.coefficient(t).neg());
            for r in 0..k {
                let mut entry = Elem::<F>::ZERO;
                for (j, a_poly) in p.a_primes.iter().enumerate() {
                    if r < j || t + j < r {
                        continue;
                    }
                    let a_deg = t + j - r;
                    let a_coeff = a_poly.coefficient(a_deg);
                    if a_coeff.is_zero() {
                        continue;
                    }
                    let bin = binomial::<F>(r, j);
                    if !bin.is_zero() {
                        entry = entry.add(a_coeff.mul(bin));
                    }
                }
                if !entry.is_zero() {
                    mat.set(eq_row, r, entry);
                }
            }
            eq_row += 1;
        }
    }
    solve_ple_system(mat, &rhs, k, limits)
}

fn solve_ple_system<F: FieldBuffer>(
    mat: Matrix<F>,
    rhs: &Matrix<F>,
    k: usize,
    limits: LinearLimits,
) -> Result<SolvedSpace<F>, Error> {
    let ple = Ple::decompose(mat);
    let mut origin_mat = Matrix::<F>::zeros(k, 1)
        .map_err(|e| Error::from_gfm_capacity(e, "linear solver origin"))?;
    let mut scratch = SolveScratch::new();
    if ple.solve_into(rhs, &mut origin_mat, &mut scratch).is_err() {
        return Ok(SolvedSpace::Empty);
    }

    let nullity = k - ple.rank();
    if nullity > limits.max_subspace_dimension() {
        return Err(Error::ResourceLimit {
            resource: "subspace_dimension",
            required: nullity,
            limit: limits.max_subspace_dimension(),
        });
    }

    let mut origin_coeffs = Vec::with_capacity(k);
    for r in 0..k {
        origin_coeffs.push(origin_mat.get(r, 0));
    }
    let origin = Polynomial::from_coefficients(&origin_coeffs)?;

    let mut basis = Vec::with_capacity(nullity);
    let mut col_buf = vec![Elem::<F>::ZERO; k];
    for free_idx in 0..nullity {
        ple.right_kernel_column_into(free_idx, &mut col_buf);
        basis.push(Polynomial::from_coefficients(&col_buf)?);
    }
    Ok(SolvedSpace::NonEmpty { origin, basis })
}

fn full_space_solution<F: FieldBuffer>(
    k: usize,
    limits: LinearLimits,
) -> Result<SolvedSpace<F>, Error> {
    if k > limits.max_subspace_dimension() {
        return Err(Error::ResourceLimit {
            resource: "subspace_dimension",
            required: k,
            limit: limits.max_subspace_dimension(),
        });
    }
    let mut basis = Vec::with_capacity(k);
    for r in 0..k {
        let mut p = Polynomial::<F>::zero();
        p.set_coefficient(r, Elem::<F>::ONE)?;
        basis.push(p);
    }
    Ok(SolvedSpace::NonEmpty {
        origin: Polynomial::zero(),
        basis,
    })
}

fn check_solver_budget<F: FieldBuffer>(
    num_eqs: usize,
    k: usize,
    limits: LinearLimits,
) -> Result<(), Error> {
    let entries = checked_mul(num_eqs, k, "linear solver matrix")?;
    let mat_bytes = checked_mul(entries, F::BYTES, "linear solver matrix")?;
    let rhs_bytes = checked_mul(num_eqs, F::BYTES, "linear solver rhs")?;
    let origin_bytes = checked_mul(k, F::BYTES, "linear solver origin")?;
    let total = checked_add(
        checked_add(mat_bytes, rhs_bytes, "workspace_bytes")?,
        origin_bytes,
        "workspace_bytes",
    )?;
    if total > limits.max_workspace_bytes() {
        return Err(Error::ResourceLimit {
            resource: "workspace_bytes",
            required: total,
            limit: limits.max_workspace_bytes(),
        });
    }
    Ok(())
}

fn shift_down_x<F: FieldBuffer>(poly: &Polynomial<F>, v: usize) -> Result<Polynomial<F>, Error> {
    let mut out = Polynomial::zero();
    if v == 0 || poly.is_zero() {
        out.assign_packed(poly.as_packed())?;
        return Ok(out);
    }
    let start = v * F::BYTES;
    let packed = poly.as_packed();
    if start >= packed.len() {
        return Ok(out);
    }
    out.assign_packed(&packed[start..])?;
    out.normalize();
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn finish_decode<F: FieldBuffer>(
    params: LinearParams,
    limits: LinearLimits,
    admissible_rows: usize,
    min_shifted: usize,
    max_shifted: usize,
    solved: SolvedSpace<F>,
    selection: Selection,
    order_mode: CandidateOrder,
    subspace: &mut AffineSubspace<F>,
    output: &mut CandidateList<F>,
    block_distance: impl Fn(&Polynomial<F>) -> usize,
) -> Result<LinearReport, Error> {
    match solved {
        SolvedSpace::Empty => {
            subspace.set_empty();
            output.commit_hard(&[], &[], &[], order_mode)?;
            Ok(LinearReport::new(
                params,
                None,
                EnumerationStatus::Complete,
                admissible_rows,
                0,
                0,
                min_shifted,
                max_shifted,
            ))
        }
        SolvedSpace::NonEmpty { origin, basis } => {
            let dim = basis.len();
            let candidate_space = AffineSubspace::new(origin, basis);
            let fits_cap = candidate_space
                .len_checked()
                .is_some_and(|count| count <= limits.max_candidates() as u128);
            if !fits_cap {
                output.commit_hard(&[], &[], &[], order_mode)?;
                *subspace = candidate_space;
                return Ok(LinearReport::new(
                    params,
                    Some(dim),
                    EnumerationStatus::SubspaceOnly,
                    admissible_rows,
                    0,
                    0,
                    min_shifted,
                    max_shifted,
                ));
            }

            let mut polys = Vec::new();
            let mut indices = Vec::new();
            let mut distances = Vec::new();
            let mut enumerated = 0usize;
            for item in candidate_space.iter_bounded(limits.max_candidates()) {
                let poly = item?;
                enumerated += 1;
                let dist = block_distance(&poly);
                if selection == Selection::WithinRadius && dist > params.radius() {
                    continue;
                }
                let idx = polys.len();
                polys.push(poly);
                indices.push(idx);
                distances.push(dist);
            }
            output.commit_hard(&polys, &indices, &distances, order_mode)?;
            *subspace = candidate_space;
            Ok(LinearReport::new(
                params,
                Some(dim),
                EnumerationStatus::Complete,
                admissible_rows,
                enumerated,
                indices.len(),
                min_shifted,
                max_shifted,
            ))
        }
    }
}

fn enumerate_bounded_into<F: FieldBuffer>(
    subspace: &AffineSubspace<F>,
    radius: usize,
    max_enumerate: usize,
    selection: Selection,
    order_mode: CandidateOrder,
    output: &mut CandidateList<F>,
    block_distance: impl Fn(&Polynomial<F>) -> usize,
) -> Result<(EnumerationStatus, usize), Error> {
    if subspace.is_empty() {
        output.commit_hard(&[], &[], &[], order_mode)?;
        return Ok((EnumerationStatus::Complete, 0));
    }
    let total = subspace.len_checked();
    let status = if total.is_some_and(|count| count <= max_enumerate as u128) {
        EnumerationStatus::Complete
    } else if max_enumerate == 0 {
        EnumerationStatus::SubspaceOnly
    } else {
        EnumerationStatus::Truncated
    };

    let mut polys = Vec::new();
    let mut indices = Vec::new();
    let mut distances = Vec::new();
    for item in subspace.iter_bounded(max_enumerate) {
        let poly = item?;
        let dist = block_distance(&poly);
        if selection == Selection::WithinRadius && dist > radius {
            continue;
        }
        let idx = polys.len();
        polys.push(poly);
        indices.push(idx);
        distances.push(dist);
    }
    output.commit_hard(&polys, &indices, &distances, order_mode)?;
    Ok((status, indices.len()))
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::{Elem, FiniteField};
    use poly_ring::poly::Polynomial;

    use super::{SolvedSpace, solve_differential_rows, solve_folded_rs_rows};
    use crate::params::LinearLimits;

    type Gf17 = FiniteField<17, 1>;
    type Gf256 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn f17(v: u64) -> Elem<Gf17> {
        Elem::<Gf17>::from_raw(v % 17)
    }

    fn p17(coeffs: &[u64]) -> Polynomial<Gf17> {
        let elems: Vec<_> = coeffs.iter().copied().map(f17).collect();
        Polynomial::from_coefficients(&elems).unwrap()
    }

    fn g256(v: u8) -> Elem<Gf256> {
        Elem::<Gf256>::from_raw(v)
    }

    fn p256(coeffs: &[u8]) -> Polynomial<Gf256> {
        let elems: Vec<_> = coeffs.iter().copied().map(g256).collect();
        Polynomial::from_coefficients(&elems).unwrap()
    }

    #[test]
    fn folded_rs_singular_pivot_coupled_constraint_and_trailing_degrees() {
        let limits = LinearLimits::new(8, 1024, usize::MAX);
        // gamma = 2 in GF(17) has order 8 >= k = 4.
        let gamma = f17(2);

        // 1. Singular pivot C(gamma^1) == 0 with coupled constraint on earlier free variable f_0:
        //    A_0(X) = 1 + 3X, A_1(X) = 8 (since 1 + 8*2 = 17 == 0 mod 17 => C(gamma^1) == 0!).
        //    Pick B so planted f(X) = 5 + 9X + 2X^2 + 4X^3 satisfies the row identically.
        let a0 = p17(&[1, 3]);
        let a1 = p17(&[8]);
        let f_planted = p17(&[5, 9, 2, 4]);
        let f_dilated = p17(&[5, 9 * 2, 2 * 4, 4 * 8]);
        let neg_b = a0
            .multiply(&f_planted)
            .unwrap()
            .add(&a1.multiply(&f_dilated).unwrap())
            .unwrap();
        let b = neg_b.negated();
        let crafted = vec![vec![b, a0.clone(), a1.clone()]];
        let solved = solve_folded_rs_rows(&crafted, gamma, 4, 2, limits).unwrap();
        let SolvedSpace::NonEmpty { origin, basis } = solved else {
            panic!("must be nonempty");
        };
        // Check f_0 is coupled and fixed (f_0 = 5 for every solution in the subspace!).
        assert_eq!(origin.coefficient(0), f17(5));
        for v in &basis {
            assert_eq!(v.coefficient(0), Elem::ZERO);
        }
        // Check trailing degree X^4 fixed f_3 = 4!
        assert_eq!(origin.coefficient(3), f17(4));
        for v in &basis {
            assert_eq!(v.coefficient(3), Elem::ZERO);
        }
        assert!(basis.len() <= 1);
        // Verify every basis vector lies in the exact homogeneous kernel.
        for v in &basis {
            let v_dil = p17(&[
                v.coefficient(0).to_raw(),
                v.coefficient(1).mul(gamma).to_raw(),
                v.coefficient(2).mul(gamma.mul(gamma)).to_raw(),
                v.coefficient(3).mul(gamma.mul(gamma).mul(gamma)).to_raw(),
            ]);
            let check = a0
                .multiply(v)
                .unwrap()
                .add(&a1.multiply(&v_dil).unwrap())
                .unwrap();
            assert!(check.is_zero());
        }

        // 2. X^v does NOT divide B => immediately empty!
        let bad_val = vec![vec![p17(&[1]), p17(&[0, 1]), p17(&[0, 0, 1])]];
        assert!(matches!(
            solve_folded_rs_rows(&bad_val, gamma, 4, 2, limits).unwrap(),
            SolvedSpace::Empty
        ));

        // 2b. X^v divides nonzero B cleanly (v = 1, B = -X*(2 + 3X), A_0 = X, A_1 = 0 => f = 2 + 3X).
        let div_ok = vec![vec![p17(&[0, 15, 14]), p17(&[0, 1]), Polynomial::zero()]];
        let SolvedSpace::NonEmpty { origin, basis } =
            solve_folded_rs_rows(&div_ok, gamma, 4, 2, limits).unwrap()
        else {
            panic!("expected unique f = 2 + 3X");
        };
        assert_eq!(origin, p17(&[2, 3]));
        assert_eq!(basis, []);

        // 3. Degenerate row all A_j == 0 with B != 0 => empty!
        let deg_nonzero = vec![vec![p17(&[3]), Polynomial::zero(), Polynomial::zero()]];
        assert!(matches!(
            solve_folded_rs_rows(&deg_nonzero, gamma, 4, 2, limits).unwrap(),
            SolvedSpace::Empty
        ));

        // 4. Degenerate row all A_j == 0 with B == 0 is ignored (full space when alone).
        let deg_zero = vec![vec![
            Polynomial::zero(),
            Polynomial::zero(),
            Polynomial::zero(),
        ]];
        let SolvedSpace::NonEmpty { origin, basis } =
            solve_folded_rs_rows(&deg_zero, gamma, 3, 2, limits).unwrap()
        else {
            panic!("expected full space");
        };
        assert!(origin.is_zero());
        assert_eq!(basis.len(), 3);

        // 5. Trailing degree t = k = 4 eliminates free variable f_0:
        //    A_0(X) = 1 + X^4, A_1(X) = 16 = -1. At X^0..X^3: f_0 is FREE while f_1 = f_2 = f_3 = 0.
        //    At trailing degree X^4: 1 * f_0 = -B_4 = 7, pinning f_0 uniquely to 7!
        let trailing = vec![vec![
            p17(&[0, 0, 0, 0, 10]),
            p17(&[1, 0, 0, 0, 1]),
            p17(&[16]),
        ]];
        let SolvedSpace::NonEmpty { origin, basis } =
            solve_folded_rs_rows(&trailing, gamma, 4, 2, limits).unwrap()
        else {
            panic!("expected unique singleton f = 7");
        };
        assert_eq!(origin, p17(&[7]));
        assert_eq!(basis, []);
    }

    #[test]
    fn differential_char2_row_produces_dimension_three_space() {
        let limits = LinearLimits::new(8, 1024, usize::MAX);
        // Row (0, 0, 1) encodes f'(X) = 0 over GF(2^8), k = 6 -> {f_0 + f_2 X^2 + f_4 X^4}.
        let rows = vec![vec![
            Polynomial::<Gf256>::zero(),
            Polynomial::<Gf256>::zero(),
            p256(&[1]),
        ]];
        let SolvedSpace::NonEmpty { origin, basis } =
            solve_differential_rows(&rows, 6, 2, limits).unwrap()
        else {
            panic!("expected 3D subspace");
        };
        assert!(origin.is_zero());
        assert_eq!(basis.len(), 3);

        // Degenerate nonzero B => empty.
        let bad = vec![vec![p256(&[5]), Polynomial::zero(), Polynomial::zero()]];
        assert!(matches!(
            solve_differential_rows(&bad, 6, 2, limits).unwrap(),
            SolvedSpace::Empty
        ));
    }
}
