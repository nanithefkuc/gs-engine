//! Soft-decision AG Kötter–Vardy list decoder [`KvDecoder`].

use fgf::FieldBuffer;
use fgf::binary::BinaryField;
use funcfield::params::Limits as FuncFieldLimits;
use softmetric::qary::QaryView;

#[cfg(feature = "parallel")]
use crate::batch::run_batch_par;
use crate::batch::{run_batch_seq, validate_batch_slices};
use crate::curve::candidates::CandidateList;
use crate::curve::filtration::PreparedFiltration;
use crate::curve::geometry::Geometry;
use crate::curve::params::{Bounds, max_mult_for_cost, worst_case_budget_cost};
use crate::curve::reports::DecodeReport;
use crate::curve::roots::{CurveRootConfig, PreparedRootLifter};
use crate::curve::workspace::{
    Workspace, WorkspaceCore, check_curve_scratch_budget, reserve_exact_if_needed,
};
use crate::error::Error;
use crate::evaluate::{
    prepare_dense_hard, prepare_sparse_hard, score_soft_dense_prepared, score_soft_sparse_prepared,
};
use crate::interpolation::{MatrixView, MultiplicityMatrix};
use crate::kv::assignment::{assign_dense_into, assign_sparse_into, report_for_view};
use crate::kv::{AssignmentReport, Budget, Config, SparseView, UniformRowPolicy};
use crate::list::Metrics;
use crate::params::Limits;

/// Prepared soft-decision AG Kötter–Vardy algebraic list decoder over
/// `C_L(D, G)`.
///
/// Precomputes the curve filtration and `P_0` root-lifting tables once up to
/// [`Self::max_prepared_constraint_cost`], so steady-state decode calls perform
/// zero Riemann–Roch computations and zero heap allocations on warmed
/// workspaces (`A4`, `C10c`).
#[derive(Clone, Debug)]
pub struct KvDecoder<F: FieldBuffer> {
    geometry: Geometry<F>,
    config: Config,
    limits: Limits,
    max_prepared_constraint_cost: usize,
    filtration: PreparedFiltration<F>,
    lifter: PreparedRootLifter<F>,
    root_config: CurveRootConfig<F>,
}

impl<F: FieldBuffer> KvDecoder<F> {
    /// Construct a soft-decision AG KV decoder precomputed up to the exact
    /// worst-case constraint cost implied by `config.budget()` and `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::ReserveFailed`],
    /// [`Error::GeometryOverflow`], or [`Error::CurveComputationFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `config.dimension() != geometry.dimension()`.
    #[track_caller]
    pub fn new(
        geometry: Geometry<F>,
        config: Config,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        assert_eq!(
            config.dimension(),
            geometry.dimension(),
            "curve::KvDecoder::new: config dimension {} does not match geometry dimension {}",
            config.dimension(),
            geometry.dimension()
        );
        let prepared_cost = worst_case_budget_cost(config.budget(), limits);
        Self::finish_new(
            geometry,
            config,
            prepared_cost,
            limits,
            ff_limits,
            CurveRootConfig::generic(),
        )
    }

    /// Construct a soft-decision AG KV decoder with zero-allocation binary
    /// base-field root extraction.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::ReserveFailed`],
    /// [`Error::GeometryOverflow`], or [`Error::CurveComputationFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `config.dimension() != geometry.dimension()`.
    #[track_caller]
    pub fn new_binary(
        geometry: Geometry<F>,
        config: Config,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        assert_eq!(
            config.dimension(),
            geometry.dimension(),
            "curve::KvDecoder::new_binary: config dimension {} does not match geometry dimension {}",
            config.dimension(),
            geometry.dimension()
        );
        let prepared_cost = worst_case_budget_cost(config.budget(), limits);
        Self::finish_new(
            geometry,
            config,
            prepared_cost,
            limits,
            ff_limits,
            CurveRootConfig::binary(),
        )
    }

    /// Construct a soft-decision AG KV decoder with an explicit prepared
    /// constraint-cost ceiling `max_constraint_cost` (for example, extra
    /// headroom for [`Self::decode_matrix_into`]).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::ReserveFailed`],
    /// [`Error::GeometryOverflow`], or [`Error::CurveComputationFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `config.dimension() != geometry.dimension()`.
    #[track_caller]
    pub fn with_max_constraint_cost(
        geometry: Geometry<F>,
        config: Config,
        max_constraint_cost: usize,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        assert_eq!(
            config.dimension(),
            geometry.dimension(),
            "curve::KvDecoder::with_max_constraint_cost: config dimension {} does not match geometry dimension {}",
            config.dimension(),
            geometry.dimension()
        );
        Self::finish_new(
            geometry,
            config,
            max_constraint_cost,
            limits,
            ff_limits,
            CurveRootConfig::generic(),
        )
    }

    /// Construct a binary-accelerated soft-decision AG KV decoder with an
    /// explicit prepared constraint-cost ceiling `max_constraint_cost`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::ReserveFailed`],
    /// [`Error::GeometryOverflow`], or [`Error::CurveComputationFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `config.dimension() != geometry.dimension()`.
    #[track_caller]
    pub fn with_max_constraint_cost_binary(
        geometry: Geometry<F>,
        config: Config,
        max_constraint_cost: usize,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        assert_eq!(
            config.dimension(),
            geometry.dimension(),
            "curve::KvDecoder::with_max_constraint_cost_binary: config dimension {} does not match geometry dimension {}",
            config.dimension(),
            geometry.dimension()
        );
        Self::finish_new(
            geometry,
            config,
            max_constraint_cost,
            limits,
            ff_limits,
            CurveRootConfig::binary(),
        )
    }

    fn finish_new(
        geometry: Geometry<F>,
        config: Config,
        max_prepared_constraint_cost: usize,
        limits: Limits,
        ff_limits: FuncFieldLimits,
        root_config: CurveRootConfig<F>,
    ) -> Result<Self, Error> {
        if max_prepared_constraint_cost > limits.max_constraints() {
            return Err(Error::ResourceLimit {
                resource: "constraints",
                required: max_prepared_constraint_cost,
                limit: limits.max_constraints(),
            });
        }
        let max_bounds = Bounds::for_cost(
            geometry.genus(),
            geometry.divisor_degree(),
            max_prepared_constraint_cost,
            limits.max_y_degree(),
        )?;
        let max_mult =
            max_mult_for_cost(max_prepared_constraint_cost).min(limits.max_multiplicity());

        let filtration = PreparedFiltration::new_pinned(
            &geometry, max_bounds, max_mult, true, limits, ff_limits,
        )?;
        let lifter = PreparedRootLifter::new(&geometry, max_bounds.degree_bound(), ff_limits)?;
        let max_rows = filtration.max_solver_rows(max_prepared_constraint_cost);
        check_curve_scratch_budget::<F>(
            max_rows,
            filtration.total_cols(),
            max_bounds.y_degree(),
            max_bounds.degree_bound(),
            true,
            limits,
        )?;

        Ok(Self {
            geometry,
            config,
            limits,
            max_prepared_constraint_cost,
            filtration,
            lifter,
            root_config,
        })
    }

    /// Underlying validated AG code geometry.
    #[must_use]
    pub const fn geometry(&self) -> &Geometry<F> {
        &self.geometry
    }

    /// Active Kötter–Vardy configuration.
    #[must_use]
    pub const fn config(&self) -> Config {
        self.config
    }

    /// Prepared Hasse constraint-cost ceiling supported without recomputing
    /// Riemann–Roch spaces.
    #[must_use]
    pub const fn max_prepared_constraint_cost(&self) -> usize {
        self.max_prepared_constraint_cost
    }

    /// Allocate a pre-warmed reusable [`Workspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        let max_rows = self
            .filtration
            .max_solver_rows(self.max_prepared_constraint_cost);
        let max_roots = self
            .filtration
            .max_y_degree()
            .min(self.limits.max_output_roots())
            .max(1);
        let assigned = self.multiplicity_matrix()?;
        Workspace::for_decoder(
            max_rows,
            self.filtration.total_cols(),
            self.filtration.max_y_degree(),
            self.filtration.max_degree_bound(),
            self.geometry.dimension(),
            self.geometry.code_length(),
            max_roots,
            Some(assigned),
        )
    }

    /// Allocate a reusable [`CandidateList`] sized for prepared `Y`-degree and
    /// geometry.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        let cap = self
            .filtration
            .max_y_degree()
            .min(self.limits.max_output_roots());
        CandidateList::with_capacity(cap, self.geometry.dimension(), self.geometry.code_length())
    }

    /// Allocate a reusable [`MultiplicityMatrix`] sized for this decoder's
    /// configured budget and geometry.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn multiplicity_matrix(&self) -> Result<MultiplicityMatrix<F>, Error> {
        let rows = self.geometry.code_length();
        let cap_per_row = self.config.retained_symbols().unwrap_or(rows);
        let entry_cap = match self.config.budget() {
            Budget::Sum(sum) => sum.min(rows.saturating_mul(cap_per_row)),
            Budget::Cost(cost) => cost.min(rows.saturating_mul(cap_per_row)),
        };
        MultiplicityMatrix::with_capacity(rows, entry_cap)
    }

    /// Compute multiplicity assignment from dense [`QaryView`] into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid soft input, unsatisfied budget, or resource
    /// limit.
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.geometry().code_length()`.
    #[track_caller]
    pub fn assign_into(
        &self,
        input: QaryView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut MultiplicityMatrix<F>,
    ) -> Result<AssignmentReport, Error> {
        assert_eq!(
            input.rows(),
            self.geometry.code_length(),
            "curve::KvDecoder::assign_into: row count {} does not match code length {}",
            input.rows(),
            self.geometry.code_length()
        );
        assign_dense_into(
            input,
            self.config,
            self.limits,
            &mut workspace.kv_assignment,
            output,
        )
    }

    /// Compute multiplicity assignment from [`SparseView`] into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid sparse input, unsatisfied budget, or
    /// resource limit.
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.geometry().code_length()`.
    #[track_caller]
    pub fn assign_sparse_into(
        &self,
        input: SparseView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut MultiplicityMatrix<F>,
    ) -> Result<AssignmentReport, Error> {
        assert_eq!(
            input.rows(),
            self.geometry.code_length(),
            "curve::KvDecoder::assign_sparse_into: row count {} does not match code length {}",
            input.rows(),
            self.geometry.code_length()
        );
        assign_sparse_into(
            input,
            self.config,
            self.limits,
            &mut workspace.kv_assignment,
            output,
        )
    }

    /// Decode from dense [`QaryView`] into `output`, reusing `workspace`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid soft input, resource limit violation, or
    /// allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.geometry().code_length()`.
    #[track_caller]
    pub fn decode_into(
        &self,
        input: QaryView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<DecodeReport, Error> {
        let n = self.geometry.code_length();
        assert_eq!(
            input.rows(),
            n,
            "curve::KvDecoder::decode_into: row count {} does not match code length {n}",
            input.rows()
        );
        let assignment = assign_dense_into(
            input,
            self.config,
            self.limits,
            &mut workspace.kv_assignment,
            &mut workspace.kv_assigned,
        )?;
        self.decode_dense_with_matrix(
            workspace.kv_assigned.as_view(),
            assignment,
            input,
            &mut workspace.core,
            output,
        )
    }

    /// Decode from [`SparseView`] into `output`, reusing `workspace`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on invalid sparse input, resource limit violation, or
    /// allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.geometry().code_length()`.
    #[track_caller]
    pub fn decode_sparse_into(
        &self,
        input: SparseView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<DecodeReport, Error> {
        let n = self.geometry.code_length();
        assert_eq!(
            input.rows(),
            n,
            "curve::KvDecoder::decode_sparse_into: row count {} does not match code length {n}",
            input.rows()
        );
        let assignment = assign_sparse_into(
            input,
            self.config,
            self.limits,
            &mut workspace.kv_assignment,
            &mut workspace.kv_assigned,
        )?;
        self.decode_sparse_with_matrix(
            workspace.kv_assigned.as_view(),
            assignment,
            input,
            &mut workspace.core,
            output,
        )
    }

    /// Decode an explicit multiplicity `matrix` scored against dense [`QaryView`].
    ///
    /// Rejects matrices whose constraint cost exceeds
    /// [`Self::max_prepared_constraint_cost`] with [`Error::ResourceLimit`]
    /// without allocating new Riemann–Roch spaces. Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoInformation`], [`Error::ResourceLimit`],
    /// [`Error::ReserveFailed`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows()` or `input.rows()` differs from
    /// `self.geometry().code_length()`.
    #[track_caller]
    pub fn decode_matrix_into(
        &self,
        matrix: MatrixView<'_, F>,
        input: QaryView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<DecodeReport, Error> {
        let n = self.geometry.code_length();
        assert_eq!(
            matrix.rows(),
            n,
            "curve::KvDecoder::decode_matrix_into: matrix rows {} does not match code length {n}",
            matrix.rows()
        );
        assert_eq!(
            input.rows(),
            n,
            "curve::KvDecoder::decode_matrix_into: input rows {} does not match code length {n}",
            input.rows()
        );
        let assignment = report_for_view(matrix);
        self.decode_dense_with_matrix(matrix, assignment, input, &mut workspace.core, output)
    }

    /// Decode an explicit multiplicity `matrix` scored against [`SparseView`].
    ///
    /// Rejects matrices whose constraint cost exceeds
    /// [`Self::max_prepared_constraint_cost`] with [`Error::ResourceLimit`]
    /// without allocating new Riemann–Roch spaces. Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoInformation`], [`Error::ResourceLimit`],
    /// [`Error::ReserveFailed`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows()` or `input.rows()` differs from
    /// `self.geometry().code_length()`.
    #[track_caller]
    pub fn decode_sparse_matrix_into(
        &self,
        matrix: MatrixView<'_, F>,
        input: SparseView<'_, F>,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<DecodeReport, Error> {
        let n = self.geometry.code_length();
        assert_eq!(
            matrix.rows(),
            n,
            "curve::KvDecoder::decode_sparse_matrix_into: matrix rows {} does not match code length {n}",
            matrix.rows()
        );
        assert_eq!(
            input.rows(),
            n,
            "curve::KvDecoder::decode_sparse_matrix_into: input rows {} does not match code length {n}",
            input.rows()
        );
        let assignment = report_for_view(matrix);
        self.decode_sparse_with_matrix(matrix, assignment, input, &mut workspace.core, output)
    }

    fn decode_dense_with_matrix(
        &self,
        matrix: MatrixView<'_, F>,
        assignment: AssignmentReport,
        input: QaryView<'_, F>,
        workspace: &mut WorkspaceCore<F>,
        output: &mut CandidateList<F>,
    ) -> Result<DecodeReport, Error> {
        let (bounds, effective_degree, certified_degree, actual_y_degree, num_roots) =
            self.interpolate_and_lift(matrix, assignment, workspace)?;

        let n = self.geometry.code_length();
        let k = self.geometry.dimension();
        prepare_dense_hard(input, &mut workspace.eval_scratch);

        workspace.scored_indices.clear();
        workspace.scored_metrics.clear();
        reserve_exact_if_needed(
            &mut workspace.scored_indices,
            num_roots,
            "curve KV candidate indices",
        )?;
        reserve_exact_if_needed(
            &mut workspace.scored_metrics,
            num_roots,
            "curve KV candidate metrics",
        )?;

        let uniform_erase = self.config.uniform_rows() == UniformRowPolicy::Erase;
        let mut certified_count = 0usize;
        for c_idx in 0..num_roots {
            let eval_slice = &workspace.lifted_codewords[c_idx * n..(c_idx + 1) * n];
            let Some(metric) = score_soft_dense_prepared(
                eval_slice,
                input,
                matrix,
                certified_degree,
                uniform_erase,
                &workspace.eval_scratch,
            ) else {
                continue;
            };
            if let Metrics::Soft {
                certified: true, ..
            } = metric
            {
                certified_count += 1;
            }
            workspace.scored_indices.push(c_idx);
            workspace.scored_metrics.push(metric);
        }

        output.commit_soft(
            k,
            n,
            &workspace.lifted_canon_coords[..num_roots * k],
            &workspace.lifted_codewords[..num_roots * n],
            &workspace.scored_indices,
            &workspace.scored_metrics,
        )?;
        Ok(DecodeReport::new(
            n,
            0,
            bounds,
            effective_degree,
            certified_degree,
            actual_y_degree,
            num_roots,
            workspace.scored_indices.len(),
            certified_count,
            Some(assignment),
        ))
    }

    fn decode_sparse_with_matrix(
        &self,
        matrix: MatrixView<'_, F>,
        assignment: AssignmentReport,
        input: SparseView<'_, F>,
        workspace: &mut WorkspaceCore<F>,
        output: &mut CandidateList<F>,
    ) -> Result<DecodeReport, Error> {
        let (bounds, effective_degree, certified_degree, actual_y_degree, num_roots) =
            self.interpolate_and_lift(matrix, assignment, workspace)?;

        let n = self.geometry.code_length();
        let k = self.geometry.dimension();
        prepare_sparse_hard(input, &mut workspace.eval_scratch);

        workspace.scored_indices.clear();
        workspace.scored_metrics.clear();
        reserve_exact_if_needed(
            &mut workspace.scored_indices,
            num_roots,
            "curve KV candidate indices",
        )?;
        reserve_exact_if_needed(
            &mut workspace.scored_metrics,
            num_roots,
            "curve KV candidate metrics",
        )?;

        let uniform_erase = self.config.uniform_rows() == UniformRowPolicy::Erase;
        let mut certified_count = 0usize;
        for c_idx in 0..num_roots {
            let eval_slice = &workspace.lifted_codewords[c_idx * n..(c_idx + 1) * n];
            let Some(metric) = score_soft_sparse_prepared(
                eval_slice,
                input,
                matrix,
                certified_degree,
                uniform_erase,
                &workspace.eval_scratch,
            ) else {
                continue;
            };
            if let Metrics::Soft {
                certified: true, ..
            } = metric
            {
                certified_count += 1;
            }
            workspace.scored_indices.push(c_idx);
            workspace.scored_metrics.push(metric);
        }

        output.commit_soft(
            k,
            n,
            &workspace.lifted_canon_coords[..num_roots * k],
            &workspace.lifted_codewords[..num_roots * n],
            &workspace.scored_indices,
            &workspace.scored_metrics,
        )?;
        Ok(DecodeReport::new(
            n,
            0,
            bounds,
            effective_degree,
            certified_degree,
            actual_y_degree,
            num_roots,
            workspace.scored_indices.len(),
            certified_count,
            Some(assignment),
        ))
    }

    fn interpolate_and_lift(
        &self,
        matrix: MatrixView<'_, F>,
        assignment: AssignmentReport,
        workspace: &mut WorkspaceCore<F>,
    ) -> Result<(Bounds, usize, usize, usize, usize), Error> {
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
        let cost = matrix.cost();
        if cost > self.max_prepared_constraint_cost {
            return Err(Error::ResourceLimit {
                resource: "constraints",
                required: cost,
                limit: self.max_prepared_constraint_cost,
            });
        }
        if assignment.maximum_multiplicity() > self.filtration.max_multiplicity() {
            return Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: assignment.maximum_multiplicity(),
                limit: self.filtration.max_multiplicity(),
            });
        }

        let bounds = self
            .filtration
            .minimal_bounds_for_cost(cost, self.limits.max_y_degree())?;
        let solved = self
            .filtration
            .solve_matrix_into(matrix, bounds, workspace)?;
        let num_roots = self.lifter.extract_roots_into(
            &self.geometry,
            &self.filtration,
            &self.root_config,
            solved.effective_degree,
            solved.actual_y_degree,
            self.limits,
            workspace,
        )?;
        Ok((
            bounds,
            solved.effective_degree,
            solved.certified_degree,
            solved.actual_y_degree,
            num_roots,
        ))
    }

    /// Decode a batch of dense [`QaryView`] frames sequentially into
    /// caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if outer slice lengths differ or any frame row count mismatches
    /// `self.geometry().code_length()`.
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        inputs: &[QaryView<'_, F>],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) {
        let n = self.geometry.code_length();
        validate_batch_slices(
            "curve::KvDecoder::decode_batch_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.rows(),
                    n,
                    "curve::KvDecoder::decode_batch_into: input[{idx}] rows {} does not match code length {n}",
                    frame.rows()
                );
            },
        );
        run_batch_seq(inputs, workspaces, outputs, results, |&frame, ws, out| {
            self.decode_into(frame, ws, out)
        });
    }

    /// Decode a batch of dense [`QaryView`] frames in parallel into
    /// caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if outer slice lengths differ or any frame row count mismatches
    /// `self.geometry().code_length()`.
    #[cfg(feature = "parallel")]
    #[track_caller]
    pub fn decode_batch_par_into(
        &self,
        inputs: &[QaryView<'_, F>],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) where
        F: Send + Sync,
    {
        let n = self.geometry.code_length();
        validate_batch_slices(
            "curve::KvDecoder::decode_batch_par_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.rows(),
                    n,
                    "curve::KvDecoder::decode_batch_par_into: input[{idx}] rows {} does not match code length {n}",
                    frame.rows()
                );
            },
        );
        run_batch_par(inputs, workspaces, outputs, results, |&frame, ws, out| {
            self.decode_into(frame, ws, out)
        });
    }

    /// Decode a batch of [`SparseView`] frames sequentially into caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if outer slice lengths differ or any frame row count mismatches
    /// `self.geometry().code_length()`.
    #[track_caller]
    pub fn decode_sparse_batch_into(
        &self,
        inputs: &[SparseView<'_, F>],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) {
        let n = self.geometry.code_length();
        validate_batch_slices(
            "curve::KvDecoder::decode_sparse_batch_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.rows(),
                    n,
                    "curve::KvDecoder::decode_sparse_batch_into: input[{idx}] rows {} does not match code length {n}",
                    frame.rows()
                );
            },
        );
        run_batch_seq(inputs, workspaces, outputs, results, |&frame, ws, out| {
            self.decode_sparse_into(frame, ws, out)
        });
    }

    /// Decode a batch of [`SparseView`] frames in parallel into caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if outer slice lengths differ or any frame row count mismatches
    /// `self.geometry().code_length()`.
    #[cfg(feature = "parallel")]
    #[track_caller]
    pub fn decode_sparse_batch_par_into(
        &self,
        inputs: &[SparseView<'_, F>],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) where
        F: Send + Sync,
    {
        let n = self.geometry.code_length();
        validate_batch_slices(
            "curve::KvDecoder::decode_sparse_batch_par_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.rows(),
                    n,
                    "curve::KvDecoder::decode_sparse_batch_par_into: input[{idx}] rows {} does not match code length {n}",
                    frame.rows()
                );
            },
        );
        run_batch_par(inputs, workspaces, outputs, results, |&frame, ws, out| {
            self.decode_sparse_into(frame, ws, out)
        });
    }
}
