//! Hard-decision AG Guruswami–Sudan list decoder [`GsDecoder`].

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer};
use funcfield::divisor::Divisor;
use funcfield::params::Limits as FuncFieldLimits;

#[cfg(feature = "parallel")]
use crate::batch::run_batch_par;
use crate::batch::{run_batch_seq, validate_batch_slices};
use crate::curve::candidates::CandidateList;
use crate::curve::filtration::PreparedFiltration;
use crate::curve::geometry::Geometry;
use crate::curve::params::HardParams;
use crate::curve::reports::DecodeReport;
use crate::curve::roots::{CurveRootConfig, PreparedRootLifter};
use crate::curve::workspace::{
    Workspace, WorkspaceCore, check_curve_scratch_budget, ensure_len_copy, reserve_exact_if_needed,
};
use crate::error::Error;
use crate::evaluate::score_hard_slice;
use crate::geometry::{checked_mul, checked_triangular, validate_erasures};
use crate::gs::{CandidateOrder, Selection};
use crate::params::Limits;

/// Prepared hard-decision AG Guruswami–Sudan algebraic list decoder over
/// `C_L(D, G)`.
///
/// Construct with [`Self::new`] for general fields (zero-allocation steady-state
/// root lifting on fields with `|F| <= 1024`; bounded allocation via
/// `poly_ring::roots::base_field_roots` for degree-`>= 2` step polynomials over
/// larger odd-characteristic fields), or [`Self::new_binary`] for zero-allocation
/// characteristic-two root lifting over binary fields of any size.
#[derive(Clone, Debug)]
pub struct GsDecoder<F: FieldBuffer> {
    geometry: Geometry<F>,
    params: HardParams,
    limits: Limits,
    filtration: PreparedFiltration<F>,
    lifter: PreparedRootLifter<F>,
    root_config: CurveRootConfig<F>,
    full_constraints: usize,
    selection: Selection,
    order: CandidateOrder,
}

impl<F: FieldBuffer> GsDecoder<F> {
    /// Construct a hard-decision AG GS decoder using automatic pinned-anchor
    /// filtration for any finite field.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::InsufficientInterpolationSpace`],
    /// [`Error::ReserveFailed`], [`Error::GeometryOverflow`], or
    /// [`Error::CurveComputationFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `params` does not match `geometry` (`code_length`, `dimension`,
    /// `divisor_degree`, or `genus`).
    #[track_caller]
    pub fn new(
        geometry: Geometry<F>,
        params: HardParams,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        assert_geometry_matches_params("curve::GsDecoder::new", &geometry, params);
        Self::finish_new(
            geometry,
            None,
            params,
            limits,
            ff_limits,
            CurveRootConfig::generic(),
        )
    }

    /// Construct a hard-decision AG GS decoder with zero-allocation binary
    /// trace-splitting base-field root extraction.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::InsufficientInterpolationSpace`],
    /// [`Error::ReserveFailed`], [`Error::GeometryOverflow`], or
    /// [`Error::CurveComputationFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `params` does not match `geometry`.
    #[track_caller]
    pub fn new_binary(
        geometry: Geometry<F>,
        params: HardParams,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        assert_geometry_matches_params("curve::GsDecoder::new_binary", &geometry, params);
        Self::finish_new(
            geometry,
            None,
            params,
            limits,
            ff_limits,
            CurveRootConfig::binary(),
        )
    }

    /// Construct a hard-decision AG GS decoder targeting an explicit divisor
    /// `divisor` of degree `params.degree_bound()` (which may intersect `D` or
    /// carry negative coefficients via local trivialization).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveGeometry`], [`Error::ResourceLimit`],
    /// [`Error::InsufficientInterpolationSpace`], [`Error::ReserveFailed`],
    /// [`Error::GeometryOverflow`], or [`Error::CurveComputationFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `params` does not match `geometry`.
    #[track_caller]
    pub fn with_divisor(
        geometry: Geometry<F>,
        divisor: Divisor<F>,
        params: HardParams,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        assert_geometry_matches_params("curve::GsDecoder::with_divisor", &geometry, params);
        Self::finish_new(
            geometry,
            Some(divisor),
            params,
            limits,
            ff_limits,
            CurveRootConfig::generic(),
        )
    }

    /// Construct an explicit-divisor hard-decision AG GS decoder with
    /// zero-allocation binary base-field root extraction.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidCurveGeometry`], [`Error::ResourceLimit`],
    /// [`Error::InsufficientInterpolationSpace`], [`Error::ReserveFailed`],
    /// [`Error::GeometryOverflow`], or [`Error::CurveComputationFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `params` does not match `geometry`.
    #[track_caller]
    pub fn with_divisor_binary(
        geometry: Geometry<F>,
        divisor: Divisor<F>,
        params: HardParams,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        assert_geometry_matches_params("curve::GsDecoder::with_divisor_binary", &geometry, params);
        Self::finish_new(
            geometry,
            Some(divisor),
            params,
            limits,
            ff_limits,
            CurveRootConfig::binary(),
        )
    }

    fn finish_new(
        geometry: Geometry<F>,
        explicit_divisor: Option<Divisor<F>>,
        params: HardParams,
        limits: Limits,
        ff_limits: FuncFieldLimits,
        root_config: CurveRootConfig<F>,
    ) -> Result<Self, Error> {
        if params.multiplicity() > limits.max_multiplicity() {
            return Err(Error::ResourceLimit {
                resource: "multiplicity",
                required: params.multiplicity(),
                limit: limits.max_multiplicity(),
            });
        }
        if params.y_degree() > limits.max_y_degree() {
            return Err(Error::ResourceLimit {
                resource: "y_degree",
                required: params.y_degree(),
                limit: limits.max_y_degree(),
            });
        }
        let tri = checked_triangular(params.multiplicity(), "curve gs constraints")?;
        let full_constraints = checked_mul(geometry.code_length(), tri, "curve gs constraints")?;
        if full_constraints > limits.max_constraints() {
            return Err(Error::ResourceLimit {
                resource: "constraints",
                required: full_constraints,
                limit: limits.max_constraints(),
            });
        }

        let filtration = if let Some(divisor) = explicit_divisor {
            if !geometry.field().owns_divisor(&divisor) {
                return Err(Error::InvalidCurveGeometry {
                    reason: "target divisor belongs to a different function field",
                });
            }
            let deg_i64 = divisor.degree().map_err(Error::from_funcfield)?;
            if usize::try_from(deg_i64).ok() != Some(params.degree_bound()) {
                return Err(Error::InvalidCurveGeometry {
                    reason: "target divisor degree does not match params degree_bound",
                });
            }
            PreparedFiltration::new_fixed(
                &geometry,
                divisor,
                params.y_degree(),
                params.multiplicity(),
                true,
                limits,
                ff_limits,
            )?
        } else {
            PreparedFiltration::new_pinned(
                &geometry,
                params.bounds(),
                params.multiplicity(),
                true,
                limits,
                ff_limits,
            )?
        };

        if filtration.total_cols() <= full_constraints {
            return Err(Error::InsufficientInterpolationSpace {
                monomials: filtration.total_cols(),
                constraints: full_constraints,
            });
        }

        let lifter = PreparedRootLifter::new(&geometry, params.degree_bound(), ff_limits)?;
        check_curve_scratch_budget::<F>(
            full_constraints,
            filtration.total_cols(),
            params.y_degree(),
            params.degree_bound(),
            true,
            limits,
        )?;

        Ok(Self {
            geometry,
            params,
            limits,
            filtration,
            lifter,
            root_config,
            full_constraints,
            selection: Selection::default(),
            order: CandidateOrder::default(),
        })
    }

    /// Override candidate filtering policy (`Selection`).
    #[must_use]
    pub const fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        self
    }

    /// Override emitted candidate sort order (`CandidateOrder`).
    #[must_use]
    pub const fn with_candidate_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        self
    }

    /// Underlying validated AG code geometry.
    #[must_use]
    pub const fn geometry(&self) -> &Geometry<F> {
        &self.geometry
    }

    /// Configured base hard-decision AG GS parameters.
    #[must_use]
    pub const fn params(&self) -> HardParams {
        self.params
    }

    /// Allocate a pre-warmed reusable [`Workspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        let max_roots = self
            .params
            .y_degree()
            .min(self.limits.max_output_roots())
            .max(1);
        Workspace::for_decoder(
            self.full_constraints,
            self.filtration.total_cols(),
            self.params.y_degree(),
            self.params.degree_bound(),
            self.geometry.dimension(),
            self.geometry.code_length(),
            max_roots,
            None,
        )
    }

    /// Allocate a reusable [`CandidateList`] sized for [`Self::params`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        let cap = self.params.y_degree().min(self.limits.max_output_roots());
        CandidateList::with_capacity(cap, self.geometry.dimension(), self.geometry.code_length())
    }

    /// Decode one received word `received` into `output`, reusing `workspace`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `received.len() != self.geometry().code_length()`.
    #[track_caller]
    pub fn decode_into(
        &self,
        received: &[Elem<F>],
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<DecodeReport, Error> {
        let n = self.geometry.code_length();
        assert_eq!(
            received.len(),
            n,
            "curve::GsDecoder::decode_into: received length {} does not match code length {n}",
            received.len()
        );
        let bounds = self.params.bounds();
        let solved = self.filtration.solve_uniform_into(
            received,
            None,
            self.params.multiplicity(),
            self.full_constraints,
            bounds,
            &mut workspace.core,
        )?;
        let num_roots = self.lifter.extract_roots_into(
            &self.geometry,
            &self.filtration,
            &self.root_config,
            solved.effective_degree,
            solved.actual_y_degree,
            self.limits,
            &mut workspace.core,
        )?;
        let (kept, certified) = self.score_and_commit(
            received,
            self.params.radius(),
            None,
            num_roots,
            &mut workspace.core,
            output,
        )?;
        Ok(DecodeReport::new(
            n,
            0,
            bounds,
            solved.effective_degree,
            solved.certified_degree,
            solved.actual_y_degree,
            num_roots,
            kept,
            certified,
            None,
        ))
    }

    /// Decode `received` excluding coordinates listed in `erasures`, reusing
    /// `workspace`.
    ///
    /// Uses the prepared filtration with zero steady-state RR recomputation.
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientSupport`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `received.len() != self.geometry().code_length()` or any
    /// erasure index is out of bounds or duplicated.
    #[track_caller]
    pub fn decode_erasures_into(
        &self,
        received: &[Elem<F>],
        erasures: &[usize],
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<DecodeReport, Error> {
        let n = self.geometry.code_length();
        assert_eq!(
            received.len(),
            n,
            "curve::GsDecoder::decode_erasures_into: received length {} does not match code length {n}",
            received.len()
        );
        validate_erasures(n, erasures);

        if erasures.is_empty() {
            return self.decode_into(received, workspace, output);
        }

        let active = n - erasures.len();
        let k = self.geometry.dimension();
        if active < k {
            return Err(Error::InsufficientSupport {
                active,
                dimension: k,
            });
        }

        let s = self.params.multiplicity();
        let tri = checked_triangular(s, "curve gs erasure constraints")?;
        let eff_constraints = checked_mul(active, tri, "curve gs erasure constraints")?;
        let eff_bounds = self
            .filtration
            .minimal_bounds_for_cost(eff_constraints, self.params.y_degree())?;
        let max_agree_score = checked_mul(s, active, "curve gs erasure agreement score")?;
        if eff_bounds.degree_bound() >= max_agree_score {
            return Err(Error::NoFeasibleParameters {
                active,
                dimension: k,
                radius: 0,
            });
        }
        let eff_radius = active
            .saturating_sub(eff_bounds.degree_bound() / s + 1)
            .min(self.params.radius());

        ensure_len_copy(
            &mut workspace.core.erased_mask,
            n,
            false,
            "curve erasure mask",
        )?;
        workspace.core.erased_mask[..n].fill(false);
        for &pos in erasures {
            workspace.core.erased_mask[pos] = true;
        }
        let mask = core::mem::take(&mut workspace.core.erased_mask);
        let res = (|| -> Result<DecodeReport, Error> {
            let solved = self.filtration.solve_uniform_into(
                received,
                Some(&mask[..n]),
                s,
                eff_constraints,
                eff_bounds,
                &mut workspace.core,
            )?;
            let num_roots = self.lifter.extract_roots_into(
                &self.geometry,
                &self.filtration,
                &self.root_config,
                solved.effective_degree,
                solved.actual_y_degree,
                self.limits,
                &mut workspace.core,
            )?;
            let (kept, certified) = self.score_and_commit(
                received,
                eff_radius,
                Some(&mask[..n]),
                num_roots,
                &mut workspace.core,
                output,
            )?;
            Ok(DecodeReport::new(
                active,
                erasures.len(),
                eff_bounds,
                solved.effective_degree,
                solved.certified_degree,
                solved.actual_y_degree,
                num_roots,
                kept,
                certified,
                None,
            ))
        })();
        workspace.core.erased_mask = mask;
        res
    }

    fn score_and_commit(
        &self,
        received: &[Elem<F>],
        radius: usize,
        erased_mask: Option<&[bool]>,
        num_roots: usize,
        workspace: &mut WorkspaceCore<F>,
        output: &mut CandidateList<F>,
    ) -> Result<(usize, usize), Error> {
        let n = self.geometry.code_length();
        let k = self.geometry.dimension();
        workspace.scored_indices.clear();
        workspace.scored_distances.clear();
        reserve_exact_if_needed(
            &mut workspace.scored_indices,
            num_roots,
            "curve GS candidate indices",
        )?;
        reserve_exact_if_needed(
            &mut workspace.scored_distances,
            num_roots,
            "curve GS candidate distances",
        )?;

        let mut certified = 0usize;
        for c_idx in 0..num_roots {
            let evals = &workspace.lifted_codewords[c_idx * n..(c_idx + 1) * n];
            let distance = match erased_mask {
                Some(mask) => evals
                    .iter()
                    .zip(received.iter())
                    .zip(mask.iter())
                    .filter(|((_, _), erased)| !**erased)
                    .filter(|((eval, recv), _)| eval != recv)
                    .count(),
                None => score_hard_slice(evals, received),
            };
            let within = distance <= radius;
            if self.selection == Selection::WithinRadius && !within {
                continue;
            }
            if within {
                certified += 1;
            }
            workspace.scored_indices.push(c_idx);
            workspace.scored_distances.push(distance);
        }

        output.commit_hard(
            k,
            n,
            &workspace.lifted_canon_coords[..num_roots * k],
            &workspace.lifted_codewords[..num_roots * n],
            &workspace.scored_indices,
            &workspace.scored_distances,
            self.order,
        )?;
        Ok((workspace.scored_indices.len(), certified))
    }

    /// Decode a batch of received frames sequentially into caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if outer slice lengths differ or any frame length differs from
    /// `self.geometry().code_length()`.
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        inputs: &[&[Elem<F>]],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) {
        let n = self.geometry.code_length();
        validate_batch_slices(
            "curve::GsDecoder::decode_batch_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.len(),
                    n,
                    "curve::GsDecoder::decode_batch_into: input[{idx}] length {} does not match code length {n}",
                    frame.len()
                );
            },
        );
        run_batch_seq(inputs, workspaces, outputs, results, |frame, ws, out| {
            self.decode_into(frame, ws, out)
        });
    }

    /// Decode a batch of received frames in parallel into caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if outer slice lengths differ or any frame length differs from
    /// `self.geometry().code_length()`.
    #[cfg(feature = "parallel")]
    #[track_caller]
    pub fn decode_batch_par_into(
        &self,
        inputs: &[&[Elem<F>]],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<DecodeReport, Error>],
    ) where
        F: Send + Sync,
    {
        let n = self.geometry.code_length();
        validate_batch_slices(
            "curve::GsDecoder::decode_batch_par_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.len(),
                    n,
                    "curve::GsDecoder::decode_batch_par_into: input[{idx}] length {} does not match code length {n}",
                    frame.len()
                );
            },
        );
        run_batch_par(inputs, workspaces, outputs, results, |frame, ws, out| {
            self.decode_into(frame, ws, out)
        });
    }
}

#[track_caller]
fn assert_geometry_matches_params<F: FieldBuffer>(
    op: &'static str,
    geometry: &Geometry<F>,
    params: HardParams,
) {
    assert_eq!(
        geometry.code_length(),
        params.code_length(),
        "{op}: geometry code length {} does not match params code_length {}",
        geometry.code_length(),
        params.code_length()
    );
    assert_eq!(
        geometry.dimension(),
        params.dimension(),
        "{op}: geometry dimension {} does not match params dimension {}",
        geometry.dimension(),
        params.dimension()
    );
    assert_eq!(
        geometry.divisor_degree(),
        params.divisor_degree(),
        "{op}: geometry divisor degree {} does not match params divisor_degree {}",
        geometry.divisor_degree(),
        params.divisor_degree()
    );
    assert_eq!(
        geometry.genus(),
        params.genus(),
        "{op}: geometry genus {} does not match params genus {}",
        geometry.genus(),
        params.genus()
    );
}
