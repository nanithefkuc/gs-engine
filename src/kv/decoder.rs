//! Public Kötter–Vardy [`Decoder`], [`Config`], [`Assignment`], [`Budget`], and reports.

use alloc::vec::Vec;

use butterfly_fft::ntt::NttPlan;
use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;
use softmetric::qary::QaryView;

#[cfg(feature = "parallel")]
use crate::batch::run_batch_par;
use crate::batch::{run_batch_seq, validate_batch_slices};
use crate::cost::{
    GeneralCostKey, InterpolationRoute, KvCostKey, select_general_route, select_kv_route,
};
use crate::domain::PreparedGeometry;
use crate::error::Error;
use crate::evaluate::{
    evaluate_candidates_into, prepare_dense_hard, prepare_sparse_hard, score_soft_dense_prepared,
    score_soft_sparse_prepared,
};
use crate::geometry::checked_mul;
use crate::interpolation::koetter::interpolate_koetter_into;
use crate::interpolation::module::interpolate_module_into;
use crate::interpolation::reencode::interpolate_kv_reencode_into;
use crate::interpolation::verify::verify_hasse_rows;
use crate::interpolation::{MatrixView, MultiplicityMatrix};
use crate::kv::assignment::{assign_dense_into, assign_sparse_into, report_for_view};
use crate::kv::{SparseView, Workspace};
use crate::list::{CandidateList, Metrics};
use crate::params::{InterpolationBounds, Limits, validate_limits_and_resources};
use crate::roots::{RootConfig, extract_roots_into};

/// Multiplicity assignment algorithm mapping posterior probabilities to nonnegative integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Assignment {
    /// Exact greedy unit-marginal marginal-utility heap assignment.
    Greedy,
    /// Bounded proportional multiplicity scaling (`floor(lambda * p)` + rounding).
    Proportional,
    /// Proportional scaling topped up greedily to exhaust remaining budget cleanly.
    ProportionalFill,
}

/// Stopping rule governing total assigned interpolation budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Budget {
    /// Target total Hasse linear constraint budget `sum m*(m+1)/2 <= cost`.
    Cost(usize),
    /// Target total sum of multiplicities `sum m <= sum`.
    Sum(usize),
}

/// Handling of completely uninformative uniform coordinate rows during KV assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum UniformRowPolicy {
    /// Treat uniform rows as erasures (assign `0` multiplicity).
    #[default]
    Erase,
    /// Include uniform rows with uniform symbol mass in assignment.
    Assign,
}

/// Kötter–Vardy assignment and list-decoding configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    dimension: usize,
    budget: Budget,
    assignment: Assignment,
    uniform_rows: UniformRowPolicy,
    retained_symbols: Option<usize>,
}

impl Config {
    /// Construct KV decoder configuration for code dimension `k`, `budget`, and `assignment`.
    ///
    /// # Panics
    ///
    /// Panics if `dimension == 0`.
    #[track_caller]
    #[must_use]
    pub const fn new(dimension: usize, budget: Budget, assignment: Assignment) -> Self {
        assert!(
            dimension != 0,
            "kv::Config::new: dimension must be positive"
        );
        Self {
            dimension,
            budget,
            assignment,
            uniform_rows: UniformRowPolicy::Erase,
            retained_symbols: None,
        }
    }

    /// Set handling of uniform (uninformative) coordinate rows.
    #[must_use]
    pub const fn with_uniform_rows(mut self, policy: UniformRowPolicy) -> Self {
        self.uniform_rows = policy;
        self
    }

    /// Restrict per-coordinate assignment support to the `count` strongest symbols.
    ///
    /// # Panics
    ///
    /// Panics if `count == 0`.
    #[track_caller]
    #[must_use]
    pub const fn with_retained_symbols(mut self, count: usize) -> Self {
        assert!(
            count != 0,
            "kv::Config::with_retained_symbols: retained symbol count must be positive"
        );
        self.retained_symbols = Some(count);
        self
    }

    /// Code dimension `k`.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Configured multiplicity/cost budget.
    #[must_use]
    pub const fn budget(&self) -> Budget {
        self.budget
    }

    /// Multiplicity assignment strategy.
    #[must_use]
    pub const fn assignment(&self) -> Assignment {
        self.assignment
    }

    /// Policy applied to uninformative uniform rows.
    #[must_use]
    pub const fn uniform_rows(&self) -> UniformRowPolicy {
        self.uniform_rows
    }

    /// Optional per-coordinate retained symbol cap.
    #[must_use]
    pub const fn retained_symbols(&self) -> Option<usize> {
        self.retained_symbols
    }
}

/// Statistics describing an assigned or supplied [`MultiplicityMatrix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssignmentReport {
    cost: usize,
    sum: usize,
    nonzero_entries: usize,
    active_rows: usize,
    maximum_multiplicity: usize,
}

impl AssignmentReport {
    pub(crate) const fn new(
        cost: usize,
        sum: usize,
        nonzero_entries: usize,
        active_rows: usize,
        maximum_multiplicity: usize,
    ) -> Self {
        Self {
            cost,
            sum,
            nonzero_entries,
            active_rows,
            maximum_multiplicity,
        }
    }

    /// Total constraint cost `sum m*(m+1)/2`.
    #[must_use]
    pub const fn cost(&self) -> usize {
        self.cost
    }

    /// Total multiplicity sum `sum m`.
    #[must_use]
    pub const fn sum(&self) -> usize {
        self.sum
    }

    /// Count of `(coordinate, symbol)` pairs receiving `m >= 1`.
    #[must_use]
    pub const fn nonzero_entries(&self) -> usize {
        self.nonzero_entries
    }

    /// Count of coordinates with at least one positive assigned multiplicity.
    #[must_use]
    pub const fn active_rows(&self) -> usize {
        self.active_rows
    }

    /// Maximum single multiplicity entry `max m`.
    #[must_use]
    pub const fn maximum_multiplicity(&self) -> usize {
        self.maximum_multiplicity
    }
}

/// Telemetry returned by a Kötter–Vardy decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    assignment: AssignmentReport,
    bounds: InterpolationBounds,
    weighted_degree: usize,
    roots_examined: usize,
    candidates: usize,
    certified_candidates: usize,
}

impl Report {
    pub(crate) const fn new(
        assignment: AssignmentReport,
        bounds: InterpolationBounds,
        weighted_degree: usize,
        roots_examined: usize,
        candidates: usize,
        certified_candidates: usize,
    ) -> Self {
        Self {
            assignment,
            bounds,
            weighted_degree,
            roots_examined,
            candidates,
            certified_candidates,
        }
    }

    /// Statistics of the multiplicity matrix used during interpolation.
    #[must_use]
    pub const fn assignment(&self) -> AssignmentReport {
        self.assignment
    }

    /// Target interpolation degree bounds.
    #[must_use]
    pub const fn bounds(&self) -> InterpolationBounds {
        self.bounds
    }

    /// Actual `(1, k - 1)`-weighted degree of the interpolated bivariate polynomial.
    #[must_use]
    pub const fn weighted_degree(&self) -> usize {
        self.weighted_degree
    }

    /// Distinct univariate roots emitted by root lifting prior to message verification.
    #[must_use]
    pub const fn roots_examined(&self) -> usize {
        self.roots_examined
    }

    /// Total verified candidates stored in [`CandidateList`].
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.candidates
    }

    /// Count of candidates whose score strictly exceeds `weighted_degree`.
    #[must_use]
    pub const fn certified_candidates(&self) -> usize {
        self.certified_candidates
    }
}

/// Prepared soft-decision Kötter–Vardy algebraic list decoder.
#[derive(Clone, Debug)]
pub struct Decoder<F: FieldBuffer> {
    geometry: PreparedGeometry<F>,
    config: Config,
    limits: Limits,
    root_config: RootConfig<F>,
}

impl<F: FieldBuffer> Decoder<F> {
    /// Construct a soft-decision decoder over `domain` for any field.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if domain precomputation fails.
    ///
    /// # Panics
    ///
    /// Panics if `config.dimension() > domain.len()`.
    #[track_caller]
    pub fn new(domain: EvaluationDomain<F>, config: Config, limits: Limits) -> Result<Self, Error> {
        assert!(
            config.dimension() <= domain.len(),
            "kv::Decoder::new: dimension {} exceeds domain length {}",
            config.dimension(),
            domain.len()
        );
        Ok(Self {
            geometry: PreparedGeometry::from_domain(domain)?,
            config,
            limits,
            root_config: RootConfig::generic(),
        })
    }

    /// Construct a soft-decision decoder with binary AFFT & divide-and-conquer acceleration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if domain precomputation fails.
    ///
    /// # Panics
    ///
    /// Panics if `config.dimension() > domain.len()`.
    #[track_caller]
    pub fn new_binary(
        domain: EvaluationDomain<F>,
        config: Config,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        assert!(
            config.dimension() <= domain.len(),
            "kv::Decoder::new_binary: dimension {} exceeds domain length {}",
            config.dimension(),
            domain.len()
        );
        Ok(Self {
            geometry: PreparedGeometry::from_binary_domain(domain)?,
            config,
            limits,
            root_config: RootConfig::binary(),
        })
    }

    /// Construct a soft-decision decoder over multiplicative NTT coset `x_i = shift * omega^i`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `shift.is_zero()` or `config.dimension() > plan.size()`.
    #[track_caller]
    pub fn new_ntt(
        plan: NttPlan<F>,
        shift: Elem<F>,
        config: Config,
        limits: Limits,
    ) -> Result<Self, Error> {
        assert!(
            config.dimension() <= plan.size(),
            "kv::Decoder::new_ntt: dimension {} exceeds plan size {}",
            config.dimension(),
            plan.size()
        );
        Ok(Self {
            geometry: PreparedGeometry::from_ntt(plan, shift)?,
            config,
            limits,
            root_config: RootConfig::generic(),
        })
    }

    /// Active KV configuration.
    #[must_use]
    pub const fn config(&self) -> Config {
        self.config
    }

    /// Evaluation domain points in coordinate order.
    #[must_use]
    pub fn points(&self) -> &[Elem<F>] {
        self.geometry.points()
    }

    /// Allocate reusable decoder workspace.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] on allocation failure.
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        Ok(Workspace::with_matrix(self.multiplicity_matrix()?))
    }

    /// Allocate reusable [`CandidateList`] sized for [`Limits::max_y_degree`] and `config.dimension()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        CandidateList::with_capacity(self.limits.max_y_degree(), self.config.dimension())
    }

    /// Allocate reusable [`MultiplicityMatrix`] sized for dense or retained KV assignment.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn multiplicity_matrix(&self) -> Result<MultiplicityMatrix<F>, Error> {
        let rows = self.geometry.len();
        let entry_cap = match self.config.budget() {
            Budget::Sum(sum) => {
                sum.min(rows.saturating_mul(self.config.retained_symbols().unwrap_or(rows)))
            }
            Budget::Cost(cost) => {
                cost.min(rows.saturating_mul(self.config.retained_symbols().unwrap_or(rows)))
            }
        };
        MultiplicityMatrix::with_capacity(rows, entry_cap)
    }

    /// Compute multiplicity assignment from dense [`QaryView`] into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid soft input, unsatisfied budget, or resource limit.
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.points().len()`.
    #[track_caller]
    pub fn assign_into(
        &self,
        input: QaryView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut MultiplicityMatrix<F>,
    ) -> Result<AssignmentReport, Error> {
        assert_eq!(
            input.rows(),
            self.geometry.len(),
            "kv::Decoder::assign_into: row count {} does not match domain length {}",
            input.rows(),
            self.geometry.len()
        );
        assign_dense_into(
            input,
            self.config,
            self.limits,
            &mut workspace.assignment,
            output,
        )
    }

    /// Compute multiplicity assignment from [`SparseView`] into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid sparse input, unsatisfied budget, or resource limit.
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.points().len()`.
    #[track_caller]
    pub fn assign_sparse_into(
        &self,
        input: SparseView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut MultiplicityMatrix<F>,
    ) -> Result<AssignmentReport, Error> {
        assert_eq!(
            input.rows(),
            self.geometry.len(),
            "kv::Decoder::assign_sparse_into: row count {} does not match domain length {}",
            input.rows(),
            self.geometry.len()
        );
        assign_sparse_into(
            input,
            self.config,
            self.limits,
            &mut workspace.assignment,
            output,
        )
    }

    /// Decode from dense [`QaryView`] into `output`, reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid soft input, resource limit, or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.points().len()`.
    #[track_caller]
    pub fn decode_into(
        &self,
        input: QaryView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<Report, Error> {
        self.decode_with_route_into(input, workspace, output, None)
    }

    #[track_caller]
    pub(crate) fn decode_with_route_into(
        &self,
        input: QaryView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
        forced_route: Option<InterpolationRoute>,
    ) -> Result<Report, Error> {
        let n = self.geometry.len();
        assert_eq!(
            input.rows(),
            n,
            "kv::Decoder::decode_into: row count {} does not match domain length {n}",
            input.rows()
        );
        let report = assign_dense_into(
            input,
            self.config,
            self.limits,
            &mut workspace.assignment,
            &mut workspace.assigned,
        )?;
        let matrix = workspace.assigned.as_view();
        self.decode_dense_with_matrix_inner(
            matrix,
            report,
            input,
            &mut workspace.geometry,
            &mut workspace.koetter,
            &mut workspace.module,
            &mut workspace.reencode,
            &mut workspace.roots,
            &mut workspace.eval,
            &mut workspace.row_bank,
            &mut workspace.shifted_roots,
            &mut workspace.shift_poly,
            &mut workspace.scored_indices,
            &mut workspace.scored_metrics,
            output,
            forced_route,
        )
    }

    /// Decode from [`SparseView`] into `output`, reusing `workspace`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid sparse input, resource limit, or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.points().len()`.
    #[track_caller]
    pub fn decode_sparse_into(
        &self,
        input: SparseView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<Report, Error> {
        self.decode_sparse_with_route_into(input, workspace, output, None)
    }

    #[track_caller]
    pub(crate) fn decode_sparse_with_route_into(
        &self,
        input: SparseView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
        forced_route: Option<InterpolationRoute>,
    ) -> Result<Report, Error> {
        let n = self.geometry.len();
        assert_eq!(
            input.rows(),
            n,
            "kv::Decoder::decode_sparse_into: row count {} does not match domain length {n}",
            input.rows()
        );
        let report = assign_sparse_into(
            input,
            self.config,
            self.limits,
            &mut workspace.assignment,
            &mut workspace.assigned,
        )?;
        let matrix = workspace.assigned.as_view();
        self.decode_sparse_with_matrix_inner(
            matrix,
            report,
            input,
            &mut workspace.geometry,
            &mut workspace.koetter,
            &mut workspace.module,
            &mut workspace.reencode,
            &mut workspace.roots,
            &mut workspace.eval,
            &mut workspace.row_bank,
            &mut workspace.shifted_roots,
            &mut workspace.shift_poly,
            &mut workspace.scored_indices,
            &mut workspace.scored_metrics,
            output,
            forced_route,
        )
    }

    /// Decode an explicit multiplicity `matrix` scored against dense [`QaryView`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on insufficient space, resource limit, or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows() != self.points().len()` or `input.rows() != self.points().len()`.
    #[track_caller]
    pub fn decode_matrix_into(
        &self,
        matrix: MatrixView<'_, F>,
        input: QaryView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<Report, Error> {
        self.decode_matrix_with_route_into(matrix, input, workspace, output, None)
    }

    #[track_caller]
    pub(crate) fn decode_matrix_with_route_into(
        &self,
        matrix: MatrixView<'_, F>,
        input: QaryView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
        forced_route: Option<InterpolationRoute>,
    ) -> Result<Report, Error> {
        let n = self.geometry.len();
        assert_eq!(
            matrix.rows(),
            n,
            "kv::Decoder::decode_matrix_into: matrix rows {} does not match domain length {n}",
            matrix.rows()
        );
        assert_eq!(
            input.rows(),
            n,
            "kv::Decoder::decode_matrix_into: input rows {} does not match domain length {n}",
            input.rows()
        );
        let assignment = report_for_view(matrix);
        self.decode_dense_with_matrix_inner(
            matrix,
            assignment,
            input,
            &mut workspace.geometry,
            &mut workspace.koetter,
            &mut workspace.module,
            &mut workspace.reencode,
            &mut workspace.roots,
            &mut workspace.eval,
            &mut workspace.row_bank,
            &mut workspace.shifted_roots,
            &mut workspace.shift_poly,
            &mut workspace.scored_indices,
            &mut workspace.scored_metrics,
            output,
            forced_route,
        )
    }

    /// Decode an explicit multiplicity `matrix` scored against [`SparseView`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on insufficient space, resource limit, or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows() != self.points().len()` or `input.rows() != self.points().len()`.
    #[track_caller]
    pub fn decode_sparse_matrix_into(
        &self,
        matrix: MatrixView<'_, F>,
        input: SparseView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<Report, Error> {
        let n = self.geometry.len();
        assert_eq!(
            matrix.rows(),
            n,
            "kv::Decoder::decode_sparse_matrix_into: matrix rows {} does not match domain length {n}",
            matrix.rows()
        );
        assert_eq!(
            input.rows(),
            n,
            "kv::Decoder::decode_sparse_matrix_into: input rows {} does not match domain length {n}",
            input.rows()
        );
        let assignment = report_for_view(matrix);
        self.decode_sparse_with_matrix_inner(
            matrix,
            assignment,
            input,
            &mut workspace.geometry,
            &mut workspace.koetter,
            &mut workspace.module,
            &mut workspace.reencode,
            &mut workspace.roots,
            &mut workspace.eval,
            &mut workspace.row_bank,
            &mut workspace.shifted_roots,
            &mut workspace.shift_poly,
            &mut workspace.scored_indices,
            &mut workspace.scored_metrics,
            output,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_dense_with_matrix_inner(
        &self,
        matrix: MatrixView<'_, F>,
        assignment: AssignmentReport,
        input: QaryView<'_, F>,
        geometry: &mut crate::domain::GeometryScratch<F>,
        koetter: &mut crate::interpolation::koetter::KoetterScratch<F>,
        module: &mut crate::interpolation::module::ModuleScratch<F>,
        reencode: &mut crate::interpolation::reencode::KvReencodeScratch<F>,
        roots: &mut crate::roots::RootScratch<F>,
        eval: &mut crate::evaluate::EvalScratch<F>,
        row_bank: &mut Vec<Polynomial<F>>,
        shifted_roots: &mut Vec<Polynomial<F>>,
        shift_poly: &mut Polynomial<F>,
        scored_indices: &mut Vec<usize>,
        scored_metrics: &mut Vec<Metrics>,
        output: &mut CandidateList<F>,
        forced_route: Option<InterpolationRoute>,
    ) -> Result<Report, Error> {
        let (bounds, weighted_degree, num_roots, did_reencode) = self.interpolate_and_roots(
            matrix,
            assignment,
            geometry,
            koetter,
            module,
            reencode,
            roots,
            row_bank,
            shift_poly,
            forced_route,
        )?;
        let candidates: &[Polynomial<F>] = if did_reencode {
            unshift_roots(&roots.output, shift_poly, shifted_roots)?;
            &shifted_roots[..num_roots]
        } else {
            &roots.output[..num_roots]
        };

        let k = self.config.dimension();
        let n = self.geometry.len();
        evaluate_candidates_into(&self.geometry, geometry, candidates, k, eval)?;
        prepare_dense_hard(input, eval);

        scored_indices.clear();
        scored_metrics.clear();
        reserve_scored(num_roots, scored_indices, scored_metrics)?;

        let uniform_erase = self.config.uniform_rows() == UniformRowPolicy::Erase;
        let mut certified_count = 0usize;
        for c_idx in 0..num_roots {
            let eval_slice = &eval.evals[c_idx * n..(c_idx + 1) * n];
            let Some(metric) = score_soft_dense_prepared(
                eval_slice,
                input,
                matrix,
                weighted_degree,
                uniform_erase,
                eval,
            ) else {
                continue;
            };
            if let Metrics::Soft {
                certified: true, ..
            } = metric
            {
                certified_count += 1;
            }
            scored_indices.push(c_idx);
            scored_metrics.push(metric);
        }

        output.commit_soft(candidates, scored_indices, scored_metrics)?;
        Ok(Report::new(
            assignment,
            bounds,
            weighted_degree,
            num_roots,
            scored_indices.len(),
            certified_count,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_sparse_with_matrix_inner(
        &self,
        matrix: MatrixView<'_, F>,
        assignment: AssignmentReport,
        input: SparseView<'_, F>,
        geometry: &mut crate::domain::GeometryScratch<F>,
        koetter: &mut crate::interpolation::koetter::KoetterScratch<F>,
        module: &mut crate::interpolation::module::ModuleScratch<F>,
        reencode: &mut crate::interpolation::reencode::KvReencodeScratch<F>,
        roots: &mut crate::roots::RootScratch<F>,
        eval: &mut crate::evaluate::EvalScratch<F>,
        row_bank: &mut Vec<Polynomial<F>>,
        shifted_roots: &mut Vec<Polynomial<F>>,
        shift_poly: &mut Polynomial<F>,
        scored_indices: &mut Vec<usize>,
        scored_metrics: &mut Vec<Metrics>,
        output: &mut CandidateList<F>,
        forced_route: Option<InterpolationRoute>,
    ) -> Result<Report, Error> {
        let (bounds, weighted_degree, num_roots, did_reencode) = self.interpolate_and_roots(
            matrix,
            assignment,
            geometry,
            koetter,
            module,
            reencode,
            roots,
            row_bank,
            shift_poly,
            forced_route,
        )?;
        let candidates: &[Polynomial<F>] = if did_reencode {
            unshift_roots(&roots.output, shift_poly, shifted_roots)?;
            &shifted_roots[..num_roots]
        } else {
            &roots.output[..num_roots]
        };

        let k = self.config.dimension();
        let n = self.geometry.len();
        evaluate_candidates_into(&self.geometry, geometry, candidates, k, eval)?;
        prepare_sparse_hard(input, eval);

        scored_indices.clear();
        scored_metrics.clear();
        reserve_scored(num_roots, scored_indices, scored_metrics)?;

        let uniform_erase = self.config.uniform_rows() == UniformRowPolicy::Erase;
        let mut certified_count = 0usize;
        for c_idx in 0..num_roots {
            let eval_slice = &eval.evals[c_idx * n..(c_idx + 1) * n];
            let Some(metric) = score_soft_sparse_prepared(
                eval_slice,
                input,
                matrix,
                weighted_degree,
                uniform_erase,
                eval,
            ) else {
                continue;
            };
            if let Metrics::Soft {
                certified: true, ..
            } = metric
            {
                certified_count += 1;
            }
            scored_indices.push(c_idx);
            scored_metrics.push(metric);
        }

        output.commit_soft(candidates, scored_indices, scored_metrics)?;
        Ok(Report::new(
            assignment,
            bounds,
            weighted_degree,
            num_roots,
            scored_indices.len(),
            certified_count,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn interpolate_and_roots(
        &self,
        matrix: MatrixView<'_, F>,
        assignment: AssignmentReport,
        geometry: &mut crate::domain::GeometryScratch<F>,
        koetter: &mut crate::interpolation::koetter::KoetterScratch<F>,
        module: &mut crate::interpolation::module::ModuleScratch<F>,
        reencode: &mut crate::interpolation::reencode::KvReencodeScratch<F>,
        roots: &mut crate::roots::RootScratch<F>,
        row_bank: &mut Vec<Polynomial<F>>,
        shift_poly: &mut Polynomial<F>,
        forced_route: Option<InterpolationRoute>,
    ) -> Result<(InterpolationBounds, usize, usize, bool), Error> {
        if matrix.sum() == 0 {
            return Err(Error::NoInformation);
        }
        if self.limits.max_y_degree() == 0 {
            return Err(Error::ResourceLimit {
                resource: "y_degree",
                required: 1,
                limit: 0,
            });
        }
        let k = self.config.dimension();
        let n = self.geometry.len();
        let y_weight = k - 1;
        let bounds =
            InterpolationBounds::for_cost(y_weight, matrix.cost(), self.limits.max_y_degree())?;
        let _resources = validate_limits_and_resources(
            assignment.maximum_multiplicity(),
            bounds,
            matrix.cost(),
            F::BYTES,
            n,
            self.limits,
        )?;

        let has_structured = self.geometry.has_binary_cap() || self.geometry.is_ntt();
        let selected = forced_route.unwrap_or_else(|| {
            select_kv_route(KvCostKey {
                code_length: n,
                dimension: k,
                active_rows: assignment.active_rows(),
                y_degree: bounds.y_degree(),
                constraints: matrix.cost(),
                has_structured_domain: has_structured,
                element_bytes: F::BYTES,
            })
        });

        let (weighted_degree, did_reencode) = self.dispatch_kv_interpolation(
            selected,
            bounds,
            matrix,
            has_structured,
            geometry,
            koetter,
            module,
            reencode,
            row_bank,
            shift_poly,
        )?;

        if !did_reencode {
            debug_assert!(
                verify_hasse_rows(row_bank, self.geometry.points(), matrix)
                    .expect("verified KV interpolation matrix and domain")
            );
        }

        extract_roots_into(&self.root_config, row_bank, k - 1, self.limits, roots)?;
        Ok((bounds, weighted_degree, roots.output.len(), did_reencode))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_kv_interpolation(
        &self,
        selected: InterpolationRoute,
        bounds: InterpolationBounds,
        matrix: MatrixView<'_, F>,
        has_structured: bool,
        geometry: &mut crate::domain::GeometryScratch<F>,
        koetter: &mut crate::interpolation::koetter::KoetterScratch<F>,
        module: &mut crate::interpolation::module::ModuleScratch<F>,
        reencode: &mut crate::interpolation::reencode::KvReencodeScratch<F>,
        row_bank: &mut Vec<Polynomial<F>>,
        shift_poly: &mut Polynomial<F>,
    ) -> Result<(usize, bool), Error> {
        let n = self.geometry.len();
        let k = self.config.dimension();
        match selected {
            InterpolationRoute::FactoredKvReencode => {
                if let Some(deg) = interpolate_kv_reencode_into(
                    self.geometry.points(),
                    matrix,
                    k,
                    bounds,
                    reencode,
                    row_bank,
                    shift_poly,
                )? {
                    return Ok((deg, true));
                }
                let fallback = select_general_route(GeneralCostKey {
                    code_length: n,
                    y_degree: bounds.y_degree(),
                    constraints: matrix.cost(),
                    has_structured_domain: has_structured,
                    uniform_multiplicity: matrix.is_uniform(),
                });
                let deg = match fallback {
                    InterpolationRoute::Module => interpolate_module_into(
                        &self.geometry,
                        geometry,
                        matrix,
                        bounds,
                        module,
                        row_bank,
                    )?,
                    _ => interpolate_koetter_into(
                        self.geometry.points(),
                        matrix,
                        bounds,
                        koetter,
                        row_bank,
                    )?,
                };
                Ok((deg, false))
            }
            InterpolationRoute::Module | InterpolationRoute::UniformReencode => Ok((
                interpolate_module_into(
                    &self.geometry,
                    geometry,
                    matrix,
                    bounds,
                    module,
                    row_bank,
                )?,
                false,
            )),
            InterpolationRoute::Koetter => Ok((
                interpolate_koetter_into(
                    self.geometry.points(),
                    matrix,
                    bounds,
                    koetter,
                    row_bank,
                )?,
                false,
            )),
        }
    }

    /// Decode a batch of dense [`QaryView`] frames sequentially into caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if outer slice lengths differ or any frame row count mismatches `self.points().len()`.
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        inputs: &[QaryView<'_, F>],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<Report, Error>],
    ) {
        let n = self.geometry.len();
        validate_batch_slices(
            "kv::Decoder::decode_batch_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.rows(),
                    n,
                    "kv::Decoder::decode_batch_into: input[{idx}] rows {} does not match domain length {n}",
                    frame.rows()
                );
            },
        );
        run_batch_seq(inputs, workspaces, outputs, results, |&frame, ws, out| {
            self.decode_into(frame, ws, out)
        });
    }

    /// Decode a batch of dense [`QaryView`] frames in parallel into caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if outer slice lengths differ or any frame row count mismatches `self.points().len()`.
    #[cfg(feature = "parallel")]
    #[track_caller]
    pub fn decode_batch_par_into(
        &self,
        inputs: &[QaryView<'_, F>],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<Report, Error>],
    ) where
        F: Send + Sync,
    {
        let n = self.geometry.len();
        validate_batch_slices(
            "kv::Decoder::decode_batch_par_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.rows(),
                    n,
                    "kv::Decoder::decode_batch_par_into: input[{idx}] rows {} does not match domain length {n}",
                    frame.rows()
                );
            },
        );
        run_batch_par(inputs, workspaces, outputs, results, |&frame, ws, out| {
            self.decode_into(frame, ws, out)
        });
    }
}

fn unshift_roots<F: FieldBuffer>(
    roots: &[Polynomial<F>],
    shift_poly: &Polynomial<F>,
    out: &mut Vec<Polynomial<F>>,
) -> Result<(), Error> {
    if out.len() < roots.len() {
        let extra = roots.len() - out.len();
        let bytes = checked_mul(
            roots.len(),
            core::mem::size_of::<Polynomial<F>>(),
            "KV unshifted roots",
        )?;
        out.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
        out.resize_with(roots.len(), Polynomial::zero);
    }
    for (dst, src) in out[..roots.len()].iter_mut().zip(roots.iter()) {
        dst.assign_packed(src.as_packed())?;
        if !shift_poly.is_zero() {
            dst.add_assign(shift_poly)?;
        }
    }
    Ok(())
}

fn reserve_scored(
    count: usize,
    indices: &mut Vec<usize>,
    metrics: &mut Vec<Metrics>,
) -> Result<(), Error> {
    if indices.capacity() < count {
        let bytes = checked_mul(count, core::mem::size_of::<usize>(), "KV candidate indices")?;
        indices
            .try_reserve_exact(count - indices.len())
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    if metrics.capacity() < count {
        let bytes = checked_mul(
            count,
            core::mem::size_of::<Metrics>(),
            "KV candidate metrics",
        )?;
        metrics
            .try_reserve_exact(count - metrics.len())
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
    use poly_ring::eval::EvaluationDomain;
    use poly_ring::poly::Polynomial;
    use softmetric::qary::{QarySlab, QaryView};

    use super::*;
    use crate::kv::{Omitted, SparseSymbol, SparseView};

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn encode_msg<F: FieldBuffer>(points: &[Elem<F>], msg: &Polynomial<F>) -> Vec<Elem<F>> {
        points.iter().map(|&x| msg.evaluate(x)).collect()
    }

    type SparseBuffers = (Vec<usize>, Vec<SparseSymbol<Gf8>>, Vec<Omitted>);

    fn setup_gf8_kv_fixture() -> (Decoder<Gf8>, Polynomial<Gf8>, QarySlab<Gf8>, SparseBuffers) {
        let domain = EvaluationDomain::<Gf8>::additive_subspace(16).expect("subspace");
        let config = Config::new(5, Budget::Cost(60), Assignment::Greedy);
        let limits = Limits::new(8, 16, 4096, 1_000_000, 4_000_000, 100_000, 32);
        let decoder = Decoder::new_binary(domain, config, limits).expect("kv decoder");

        let msg = Polynomial::<Gf8>::from_coefficients(&[
            Elem::<Gf8>::from_index(4).unwrap(),
            Elem::<Gf8>::from_index(12).unwrap(),
            Elem::<Gf8>::from_index(1).unwrap(),
            Elem::<Gf8>::from_index(9).unwrap(),
            Elem::<Gf8>::from_index(17).unwrap(),
        ])
        .unwrap();
        let codeword = encode_msg(decoder.points(), &msg);

        let mut dense_ll = vec![-6.0_f32; 16 * 256];
        let mut offsets = vec![0usize];
        let mut entries = Vec::new();
        let mut omitted = Vec::new();
        for (i, &sym) in codeword.iter().enumerate() {
            let sym_idx = usize::try_from(sym.to_index()).unwrap();
            let runner_idx = (sym_idx + 1) % 256;
            if i < 5 {
                dense_ll[i * 256 + runner_idx] = 0.0;
                dense_ll[i * 256 + sym_idx] = -0.3;
                let mut row = vec![
                    SparseSymbol {
                        symbol: sym,
                        log_likelihood: -0.3,
                    },
                    SparseSymbol {
                        symbol: Elem::<Gf8>::from_index(runner_idx as u128).unwrap(),
                        log_likelihood: 0.0,
                    },
                ];
                row.sort_by_key(|s| s.symbol.to_index());
                entries.extend_from_slice(&row);
                omitted.push(Omitted::Background(-6.0));
            } else {
                dense_ll[i * 256 + sym_idx] = 0.0;
                entries.push(SparseSymbol {
                    symbol: sym,
                    log_likelihood: 0.0,
                });
                omitted.push(Omitted::Background(-6.0));
            }
            offsets.push(entries.len());
        }
        let slab = QarySlab::<Gf8>::from_log_likelihoods(&dense_ll).expect("qary slab");
        (decoder, msg, slab, (offsets, entries, omitted))
    }

    #[test]
    fn kv_decoder_dense_and_sparse_routes_match_and_rank_by_exact_score() {
        let (decoder, msg, slab, (offsets, entries, omitted)) = setup_gf8_kv_fixture();
        let qary: QaryView<'_, Gf8> = slab.as_view();
        let sparse = SparseView::<Gf8>::new(&offsets, &entries, &omitted).expect("sparse");
        let mut ws = decoder.workspace().expect("ws");
        let mut out_dense = decoder.candidate_list().expect("list");
        let mut out_sparse = decoder.candidate_list().expect("list");

        let r_dense = decoder
            .decode_into(qary, &mut ws, &mut out_dense)
            .expect("dense kv decode");
        let r_sparse = decoder
            .decode_sparse_into(sparse, &mut ws, &mut out_sparse)
            .expect("sparse kv decode");
        assert_eq!(r_dense.assignment(), r_sparse.assignment());
        assert_eq!(out_dense.get(0).unwrap().polynomial(), &msg);
        assert_eq!(out_sparse.get(0).unwrap().polynomial(), &msg);
        assert!(r_dense.certified_candidates() >= 1);

        // Check forced Koetter, Module, and FactoredKvReencode agree on msg recovery.
        let mut list_k = decoder.candidate_list().unwrap();
        let mut list_m = decoder.candidate_list().unwrap();
        let mut list_f = decoder.candidate_list().unwrap();
        decoder
            .decode_with_route_into(
                qary,
                &mut ws,
                &mut list_k,
                Some(InterpolationRoute::Koetter),
            )
            .expect("kv koetter");
        decoder
            .decode_with_route_into(qary, &mut ws, &mut list_m, Some(InterpolationRoute::Module))
            .expect("kv module");
        decoder
            .decode_with_route_into(
                qary,
                &mut ws,
                &mut list_f,
                Some(InterpolationRoute::FactoredKvReencode),
            )
            .expect("kv reencode");
        assert_eq!(list_k.get(0).unwrap().polynomial(), &msg);
        assert_eq!(list_m.get(0).unwrap().polynomial(), &msg);
        assert_eq!(list_f.get(0).unwrap().polynomial(), &msg);

        // Explicit matrix API reports matrix assignment stats cleanly.
        let explicit_mat = ws.assigned.clone();
        let mat_report = decoder
            .decode_matrix_into(explicit_mat.as_view(), qary, &mut ws, &mut list_m)
            .expect("explicit matrix decode");
        assert_eq!(mat_report.assignment(), r_dense.assignment());
        let sp_mat_report = decoder
            .decode_sparse_matrix_into(explicit_mat.as_view(), sparse, &mut ws, &mut list_k)
            .expect("explicit sparse matrix decode");
        assert_eq!(sp_mat_report.assignment(), r_sparse.assignment());

        // Batch sequential (and parallel if enabled).
        let inputs = vec![qary, qary];
        let mut wss = vec![decoder.workspace().unwrap(), decoder.workspace().unwrap()];
        let mut outs = vec![
            decoder.candidate_list().unwrap(),
            decoder.candidate_list().unwrap(),
        ];
        let mut res = vec![Ok(r_dense), Ok(r_dense)];
        decoder.decode_batch_into(&inputs, &mut wss, &mut outs, &mut res);
        for (r, o) in res.iter().zip(outs.iter()) {
            assert!(r.is_ok());
            assert_eq!(o.get(0).unwrap().polynomial(), &msg);
        }
        #[cfg(feature = "parallel")]
        {
            decoder.decode_batch_par_into(&inputs, &mut wss, &mut outs, &mut res);
            for (r, o) in res.iter().zip(outs.iter()) {
                assert!(r.is_ok());
                assert_eq!(o.get(0).unwrap().polynomial(), &msg);
            }
        }
    }

    #[test]
    fn kv_decoder_sparse_prime_field_and_no_information_errors() {
        let points: Vec<_> = (0..12u32).map(Elem::<Mersenne31>::from_raw).collect();
        let domain = EvaluationDomain::<Mersenne31>::arbitrary(points).expect("m31");
        let cfg = Config::new(4, Budget::Sum(24), Assignment::Greedy);
        let limits = Limits::new(8, 16, 4096, 1_000_000, 4_000_000, 100_000, 32);
        let dec = Decoder::new(domain, cfg, limits).expect("m31 kv");

        let msg = Polynomial::<Mersenne31>::from_coefficients(&[
            Elem::<Mersenne31>::from_raw(3),
            Elem::<Mersenne31>::from_raw(17),
            Elem::<Mersenne31>::from_raw(9),
            Elem::<Mersenne31>::from_raw(2),
        ])
        .unwrap();
        let cw = encode_msg(dec.points(), &msg);
        let mut offsets = vec![0usize];
        let mut entries = Vec::new();
        let omitted = vec![Omitted::Impossible; 12];
        for (i, &sym) in cw.iter().enumerate() {
            if i < 2 {
                entries.push(SparseSymbol {
                    symbol: sym,
                    log_likelihood: -0.2,
                });
                entries.push(SparseSymbol {
                    symbol: sym.add(Elem::<Mersenne31>::ONE),
                    log_likelihood: 0.0,
                });
            } else {
                entries.push(SparseSymbol {
                    symbol: sym,
                    log_likelihood: 0.0,
                });
            }
            offsets.push(entries.len());
        }
        let sparse = SparseView::new(&offsets, &entries, &omitted).expect("sparse m31");
        let mut ws = dec.workspace().unwrap();
        let mut list = dec.candidate_list().unwrap();
        let report = dec
            .decode_sparse_into(sparse, &mut ws, &mut list)
            .expect("sparse m31 kv");
        assert!(report.candidates() >= 1);
        assert_eq!(list.get(0).unwrap().polynomial(), &msg);

        // Zero-sum explicit matrix returns NoInformation and leaves output unchanged.
        let empty_mat = MultiplicityMatrix::<Mersenne31>::with_capacity(12, 0).unwrap();
        let err = dec
            .decode_sparse_matrix_into(empty_mat.as_view(), sparse, &mut ws, &mut list)
            .expect_err("empty matrix");
        assert_eq!(err, Error::NoInformation);
        assert_eq!(list.get(0).unwrap().polynomial(), &msg);
    }
}
