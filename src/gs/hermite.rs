//! Multiplicity-weighted Hermite Guruswami–Sudan algebraic list decoder (every characteristic).
//!
//! Interpolates a nonzero bivariate polynomial `Q(X, Y)` inside `<M(X), Y - R(X)>^w`
//! where `M(X) = prod_{i in A} (X - alpha_i)^m` and `R(X)` is reconstructed via
//! [`poly_ring::eval::HermitePlan`], reduces the generalized Lee–O'Sullivan basis
//! via `polymat` shifted weak-Popov reduction, and extracts degree-`< k` roots with
//! the crate's existing root extractor (generic Roth–Ruckenstein or binary Alekhnovich).
//!
//! Because `poly_ring::eval::HermitePlan` allocates during setup and jet reconstruction,
//! this decoder makes no steady-state zero-allocation claim (`A4`).

use alloc::vec;
use alloc::vec::Vec;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::eval::{EvaluationDomain, HermitePlan};
use poly_ring::poly::Polynomial;

use crate::error::Error;
use crate::geometry::{
    build_vanishing_with_multiplicity, checked_mul, checked_triangular, validate_erasures,
};
use crate::gs::{CandidateOrder, Selection};
use crate::interpolation::module::{ModuleScratch, interpolate_hermite_module_into};
use crate::list::CandidateList;
use crate::params::{HermiteParams, Limits, Resources, validate_limits_and_resources};
use crate::roots::{RootConfig, RootScratch, extract_roots_into};

/// Telemetry returned by one [`HermiteDecoder`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HermiteReport {
    params: HermiteParams,
    active: usize,
    erasures: usize,
    weighted_degree: usize,
    roots_examined: usize,
    candidates: usize,
}

impl HermiteReport {
    pub(crate) const fn new(
        params: HermiteParams,
        active: usize,
        erasures: usize,
        weighted_degree: usize,
        roots_examined: usize,
        candidates: usize,
    ) -> Self {
        Self {
            params,
            active,
            erasures,
            weighted_degree,
            roots_examined,
            candidates,
        }
    }

    /// Effective Hermite GS parameters used on the active block support.
    #[must_use]
    pub const fn params(&self) -> HermiteParams {
        self.params
    }

    /// Number of non-erased active blocks.
    #[must_use]
    pub const fn active(&self) -> usize {
        self.active
    }

    /// Number of erased blocks excluded from interpolation and scoring.
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.erasures
    }

    /// Actual `(1, k - 1)`-weighted degree of the interpolated bivariate polynomial.
    #[must_use]
    pub const fn weighted_degree(&self) -> usize {
        self.weighted_degree
    }

    /// Distinct univariate roots produced before [`Selection`] filtering.
    #[must_use]
    pub const fn roots_examined(&self) -> usize {
        self.roots_examined
    }

    /// Number of candidates committed to output [`CandidateList`].
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.candidates
    }
}

/// Reusable caller-owned scratch workspace for [`HermiteDecoder`] calls.
///
/// Module reduction and root extraction reuse retained buffers; jet interpolation
/// delegates to [`poly_ring::eval::HermitePlan`], which allocates internally.
#[derive(Debug)]
pub struct HermiteWorkspace<F: FieldBuffer> {
    module: ModuleScratch<F>,
    roots: RootScratch<F>,
    row_bank: Vec<Polynomial<F>>,
    active_points: Vec<Elem<F>>,
    active_jets: Vec<Elem<F>>,
    erased_mask: Vec<bool>,
    scored_indices: Vec<usize>,
    scored_distances: Vec<usize>,
}

impl<F: FieldBuffer> HermiteWorkspace<F> {
    pub(crate) fn new() -> Self {
        Self {
            module: ModuleScratch::new(),
            roots: RootScratch::new(),
            row_bank: Vec::new(),
            active_points: Vec::new(),
            active_jets: Vec::new(),
            erased_mask: Vec::new(),
            scored_indices: Vec::new(),
            scored_distances: Vec::new(),
        }
    }
}

/// Prepared multiplicity-weighted Hermite GS list decoder valid in every characteristic.
#[derive(Debug)]
pub struct HermiteDecoder<F: FieldBuffer> {
    points: Vec<Elem<F>>,
    vanishing: Polynomial<F>,
    hermite: HermitePlan<F>,
    params: HermiteParams,
    limits: Limits,
    resources: Resources,
    root_config: RootConfig<F>,
    selection: Selection,
    order: CandidateOrder,
}

impl<F: FieldBuffer> HermiteDecoder<F> {
    /// Construct a Hermite GS decoder over `domain` using generic finite-field root extraction.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `domain.len() != params.code_length()`.
    #[track_caller]
    pub fn new(
        domain: &EvaluationDomain<F>,
        params: HermiteParams,
        limits: Limits,
    ) -> Result<Self, Error> {
        assert_eq!(
            domain.len(),
            params.code_length(),
            "HermiteDecoder::new: domain length {} does not match params code_length {}",
            domain.len(),
            params.code_length()
        );
        Self::finish_new(
            domain.points().to_vec(),
            params,
            limits,
            RootConfig::generic(),
        )
    }

    /// Construct a Hermite GS decoder with binary root-extraction acceleration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `domain.len() != params.code_length()`.
    #[track_caller]
    pub fn new_binary(
        domain: &EvaluationDomain<F>,
        params: HermiteParams,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        assert_eq!(
            domain.len(),
            params.code_length(),
            "HermiteDecoder::new_binary: domain length {} does not match params code_length {}",
            domain.len(),
            params.code_length()
        );
        Self::finish_new(
            domain.points().to_vec(),
            params,
            limits,
            RootConfig::binary(),
        )
    }

    fn finish_new(
        points: Vec<Elem<F>>,
        params: HermiteParams,
        limits: Limits,
        root_config: RootConfig<F>,
    ) -> Result<Self, Error> {
        let m = params.block_multiplicity();
        let n = params.code_length();
        let total_symbols = checked_mul(n, m, "hermite total symbols")?;
        let constraints = checked_mul(
            total_symbols,
            checked_triangular(params.weight(), "hermite constraints")?,
            "hermite constraints",
        )?;
        let resources = validate_limits_and_resources(
            params.weight(),
            params.bounds(),
            constraints,
            F::BYTES,
            total_symbols,
            limits,
        )?;
        let mults = vec![m; n];
        let hermite = HermitePlan::new(&points, &mults).map_err(|err| match err {
            poly_ring::HermiteError::Allocation(alloc) => Error::from(alloc),
            _ => unreachable!("EvaluationDomain guarantees distinct points"),
        })?;
        let vanishing = build_vanishing_with_multiplicity(&points, m)?;
        Ok(Self {
            points,
            vanishing,
            hermite,
            params,
            limits,
            resources,
            root_config,
            selection: Selection::default(),
            order: CandidateOrder::default(),
        })
    }

    /// Override candidate acceptance policy ([`Selection`]).
    #[must_use]
    pub const fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    /// Override candidate sort order ([`CandidateOrder`]).
    #[must_use]
    pub const fn with_candidate_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        self
    }

    /// Configured base Hermite GS parameters.
    #[must_use]
    pub const fn params(&self) -> HermiteParams {
        self.params
    }

    /// Evaluation block points `alpha_0, ..., alpha_{n-1}`.
    #[must_use]
    pub fn points(&self) -> &[Elem<F>] {
        &self.points
    }

    /// Checked resource estimate for full-support decoding under [`Self::params`].
    #[must_use]
    pub const fn resources(&self) -> Resources {
        self.resources
    }

    /// Allocate a reusable [`HermiteWorkspace`].
    ///
    /// # Errors
    ///
    /// Reserved for future fallible workspace extensions.
    #[allow(clippy::unnecessary_wraps)]
    pub fn workspace(&self) -> Result<HermiteWorkspace<F>, Error> {
        Ok(HermiteWorkspace::new())
    }

    /// Allocate a reusable [`CandidateList`] sized for [`Self::params`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        CandidateList::with_capacity(self.params.y_degree(), self.params.dimension())
    }

    /// Decode `received_jets` (length `n * m`, block-major `D^[u] f(alpha_i)`) into `output`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::InsufficientInterpolationSpace`],
    /// [`Error::GeometryOverflow`], or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `received_jets.len() != params.total_symbols()`.
    #[track_caller]
    pub fn decode_into(
        &self,
        received_jets: &[Elem<F>],
        workspace: &mut HermiteWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<HermiteReport, Error> {
        let total = self.params.total_symbols();
        assert_eq!(
            received_jets.len(),
            total,
            "HermiteDecoder::decode_into: received length {} does not match n*m={total}",
            received_jets.len()
        );
        let r_poly = self.hermite.interpolate(received_jets)?;
        self.solve_with_basis(
            &self.vanishing,
            &r_poly,
            self.params,
            received_jets,
            None,
            workspace,
            output,
        )
    }

    /// Decode `received_jets` excluding erased block indices in `erasures`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientSupport`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `received_jets.len() != params.total_symbols()` or any erasure index is
    /// out of bounds or duplicated.
    #[track_caller]
    pub fn decode_erasures_into(
        &self,
        received_jets: &[Elem<F>],
        erasures: &[usize],
        workspace: &mut HermiteWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<HermiteReport, Error> {
        let n = self.params.code_length();
        let m = self.params.block_multiplicity();
        let k = self.params.dimension();
        let total = self.params.total_symbols();
        assert_eq!(
            received_jets.len(),
            total,
            "HermiteDecoder::decode_erasures_into: received length {} does not match n*m={total}",
            received_jets.len()
        );
        validate_erasures(n, erasures);

        if erasures.is_empty() {
            return self.decode_into(received_jets, workspace, output);
        }

        let active = n - erasures.len();
        let active_symbols = checked_mul(active, m, "hermite active symbols")?;
        if active_symbols < k {
            return Err(Error::InsufficientSupport {
                active: active_symbols,
                dimension: k,
            });
        }

        let eff_params = HermiteParams::search(active, m, k, self.params.radius(), self.limits)?;
        let eff_constraints = checked_mul(
            active_symbols,
            checked_triangular(eff_params.weight(), "hermite erasure constraints")?,
            "hermite erasure constraints",
        )?;
        let _eff_resources = validate_limits_and_resources(
            eff_params.weight(),
            eff_params.bounds(),
            eff_constraints,
            F::BYTES,
            active_symbols,
            self.limits,
        )?;

        ensure_vec_len(&mut workspace.erased_mask, n, false, "hermite erasure mask")?;
        workspace.erased_mask[..n].fill(false);
        for &pos in erasures {
            workspace.erased_mask[pos] = true;
        }
        workspace.active_points.clear();
        workspace.active_jets.clear();
        reserve_exact_if_needed(
            &mut workspace.active_points,
            active,
            "hermite active points",
        )?;
        reserve_exact_if_needed(
            &mut workspace.active_jets,
            active_symbols,
            "hermite active jets",
        )?;
        for idx in 0..n {
            if !workspace.erased_mask[idx] {
                workspace.active_points.push(self.points[idx]);
                workspace
                    .active_jets
                    .extend_from_slice(&received_jets[idx * m..(idx + 1) * m]);
            }
        }

        let mults = vec![m; active];
        let active_plan =
            HermitePlan::new(&workspace.active_points, &mults).map_err(|err| match err {
                poly_ring::HermiteError::Allocation(alloc) => Error::from(alloc),
                _ => unreachable!("active subset of distinct points remains distinct"),
            })?;
        let r_poly = active_plan.interpolate(&workspace.active_jets)?;
        let vanishing = build_vanishing_with_multiplicity(&workspace.active_points, m)?;

        let mut mask = core::mem::take(&mut workspace.erased_mask);
        let result = self.solve_with_basis(
            &vanishing,
            &r_poly,
            eff_params,
            received_jets,
            Some(&mask[..n]),
            workspace,
            output,
        );
        core::mem::swap(&mut workspace.erased_mask, &mut mask);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_with_basis(
        &self,
        vanishing: &Polynomial<F>,
        r_poly: &Polynomial<F>,
        eff_params: HermiteParams,
        received_jets: &[Elem<F>],
        erased_mask: Option<&[bool]>,
        workspace: &mut HermiteWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<HermiteReport, Error> {
        let weighted_degree = interpolate_hermite_module_into(
            vanishing,
            r_poly,
            eff_params.weight(),
            eff_params.bounds(),
            &mut workspace.module,
            &mut workspace.row_bank,
        )?;
        debug_assert!(verify_hermite_ideal(
            &workspace.row_bank,
            vanishing,
            r_poly,
            eff_params.weight()
        ));

        let k = eff_params.dimension();
        extract_roots_into(
            &self.root_config,
            &workspace.row_bank,
            k - 1,
            self.limits,
            &mut workspace.roots,
        )?;
        let num_roots = workspace.roots.output.len();
        let kept = self.score_and_commit(
            received_jets,
            eff_params.radius(),
            erased_mask,
            workspace,
            output,
        )?;

        let erasures = erased_mask.map_or(0, |mask| mask.iter().filter(|&&e| e).count());
        Ok(HermiteReport::new(
            eff_params,
            self.params.code_length() - erasures,
            erasures,
            weighted_degree,
            num_roots,
            kept,
        ))
    }

    fn score_and_commit(
        &self,
        received_jets: &[Elem<F>],
        radius: usize,
        erased_mask: Option<&[bool]>,
        workspace: &mut HermiteWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<usize, Error> {
        let n = self.params.code_length();
        let m = self.params.block_multiplicity();
        let candidates = &workspace.roots.output;

        workspace.scored_indices.clear();
        workspace.scored_distances.clear();
        reserve_exact_if_needed(
            &mut workspace.scored_indices,
            candidates.len(),
            "hermite candidate indices",
        )?;
        reserve_exact_if_needed(
            &mut workspace.scored_distances,
            candidates.len(),
            "hermite candidate distances",
        )?;

        for (c_idx, candidate) in candidates.iter().enumerate() {
            let mut distance = 0usize;
            for (i, &alpha) in self.points.iter().enumerate().take(n) {
                if erased_mask.is_some_and(|mask| mask[i]) {
                    continue;
                }
                let block = &received_jets[i * m..(i + 1) * m];
                let agrees = (0..m).all(|u| candidate.evaluate_hasse(alpha, u) == block[u]);
                if !agrees {
                    distance += 1;
                }
            }
            if self.selection == Selection::WithinRadius && distance > radius {
                continue;
            }
            workspace.scored_indices.push(c_idx);
            workspace.scored_distances.push(distance);
        }

        output.commit_hard(
            candidates,
            &workspace.scored_indices,
            &workspace.scored_distances,
            self.order,
        )?;
        Ok(workspace.scored_indices.len())
    }
}

/// Check `Q(X, Y) in <M, Y - R>^w` by verifying `M^{w - v} | D_Y^{[v]} Q(X, R(X))` for `0 <= v < w`.
fn verify_hermite_ideal<F: FieldBuffer>(
    rows: &[Polynomial<F>],
    vanishing: &Polynomial<F>,
    r_poly: &Polynomial<F>,
    weight: usize,
) -> bool {
    if !rows.iter().any(|row| !row.is_zero()) {
        return false;
    }
    let mut modulus = Polynomial::<F>::one().expect("one");
    for v in (0..weight).rev() {
        modulus = modulus.multiply(vanishing).expect("modulus power");
        let mut r_mod = r_poly.div_rem(&modulus).expect("div_rem").1;
        let mut acc = Polynomial::<F>::zero();
        let mut r_pow = Polynomial::<F>::one().expect("one");
        for (b, row) in rows.iter().enumerate().skip(v) {
            let factor = poly_ring::poly::binomial::<F>(b, v);
            if !factor.is_zero() && !row.is_zero() {
                let mut term = row.multiply(&r_pow).expect("mul");
                term.scale_assign(factor);
                acc.add_assign(&term).expect("add");
                acc = acc.div_rem(&modulus).expect("rem").1;
            }
            r_pow = r_pow
                .multiply(&r_mod)
                .expect("r_pow")
                .div_rem(&modulus)
                .expect("rem")
                .1;
        }
        r_mod.set_zero();
        if !acc.is_zero() {
            return false;
        }
    }
    true
}

fn reserve_exact_if_needed<T>(
    buf: &mut Vec<T>,
    needed: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.capacity() < needed {
        let bytes = checked_mul(needed, core::mem::size_of::<T>(), resource)?;
        buf.try_reserve_exact(needed - buf.len())
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    Ok(())
}

fn ensure_vec_len<T: Copy>(
    buf: &mut Vec<T>,
    required: usize,
    fill: T,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.len() < required {
        reserve_exact_if_needed(buf, required, resource)?;
        buf.resize(required, fill);
    }
    Ok(())
}
