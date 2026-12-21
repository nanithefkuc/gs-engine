//! Hard-decision GS [`Decoder`], [`Selection`], [`CandidateOrder`], and [`Report`].

use alloc::vec::Vec;

use butterfly_fft::ntt::NttPlan;
use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer};
use poly_ring::eval::{EvaluationDomain, interpolate_newton_scratch};
use poly_ring::poly::Polynomial;

#[cfg(feature = "parallel")]
use crate::batch::run_batch_par;
use crate::batch::{run_batch_seq, validate_batch_slices};
use crate::cost::{InterpolationRoute, UniformCostKey, select_uniform_route};
use crate::domain::PreparedGeometry;
use crate::error::Error;
use crate::evaluate::{evaluate_candidates_into, score_hard_slice};
use crate::geometry::{checked_mul, checked_triangular, validate_erasures};
use crate::gs::Workspace;
use crate::interpolation::koetter::interpolate_koetter_uniform_into;
use crate::interpolation::module::{
    interpolate_uniform_module_into, interpolate_uniform_module_raw_into,
};
use crate::interpolation::reencode::{
    PreparedUniformReencode, build_power_table_into, interpolate_uniform_reencode_active_into,
    interpolate_uniform_reencode_into, multiply_x_minus_in_place,
};
use crate::interpolation::verify::verify_hasse_uniform;
use crate::list::CandidateList;
use crate::params::{GsParams, Limits, Resources, validate_limits_and_resources};
use crate::roots::{RootConfig, extract_roots_into};

/// Candidate acceptance filter after bivariate root extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Selection {
    /// Emit only verified codewords whose Hamming distance over active coordinates is at most `params.radius()`.
    #[default]
    WithinRadius,
    /// Emit every verified `Y`-root `f(X)` of the interpolated polynomial with `deg(f) < k`.
    AllRoots,
}

/// Ranking order applied to emitted candidates in [`CandidateList`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CandidateOrder {
    /// Canonical coefficient order (constant term upward by element index, ties by coefficient count).
    #[default]
    Canonical,
    /// Ascending active Hamming distance, breaking ties canonically.
    Distance,
}

/// Telemetry returned by one hard-decision GS decode call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    params: GsParams,
    active: usize,
    erasures: usize,
    weighted_degree: usize,
    roots_examined: usize,
    candidates: usize,
}

impl Report {
    pub(crate) const fn new(
        params: GsParams,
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

    /// Effective GS parameter tuple used for the decoded coordinate support.
    #[must_use]
    pub const fn params(&self) -> GsParams {
        self.params
    }

    /// Count of non-erased active coordinates.
    #[must_use]
    pub const fn active(&self) -> usize {
        self.active
    }

    /// Count of explicitly erased coordinates.
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.erasures
    }

    /// Actual `(1, k - 1)`-weighted degree of the interpolated polynomial.
    #[must_use]
    pub const fn weighted_degree(&self) -> usize {
        self.weighted_degree
    }

    /// Distinct univariate roots produced prior to [`Selection`] filtering.
    #[must_use]
    pub const fn roots_examined(&self) -> usize {
        self.roots_examined
    }

    /// Count of candidates written into output [`CandidateList`].
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.candidates
    }
}

/// Prepared hard-decision Guruswami–Sudan algebraic list decoder.
#[derive(Clone, Debug)]
pub struct Decoder<F: FieldBuffer> {
    geometry: PreparedGeometry<F>,
    params: GsParams,
    limits: Limits,
    resources: Resources,
    root_config: RootConfig<F>,
    reencode: Option<PreparedUniformReencode<F>>,
    selection: Selection,
    order: CandidateOrder,
}

impl<F: FieldBuffer> Decoder<F> {
    /// Construct a decoder over `domain` using generic finite-field root extraction.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`], [`Error::ResourceLimit`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `domain.len() != params.code_length()`.
    #[track_caller]
    pub fn new(
        domain: EvaluationDomain<F>,
        params: GsParams,
        limits: Limits,
    ) -> Result<Self, Error> {
        assert_eq!(
            domain.len(),
            params.code_length(),
            "gs::Decoder::new: domain length {} does not match params code_length {}",
            domain.len(),
            params.code_length()
        );
        Self::finish_new(
            PreparedGeometry::from_domain(domain)?,
            params,
            limits,
            RootConfig::generic(),
        )
    }

    /// Construct a decoder with binary additive-FFT & divide-and-conquer acceleration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`], [`Error::ResourceLimit`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `domain.len() != params.code_length()`.
    #[track_caller]
    pub fn new_binary(
        domain: EvaluationDomain<F>,
        params: GsParams,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        assert_eq!(
            domain.len(),
            params.code_length(),
            "gs::Decoder::new_binary: domain length {} does not match params code_length {}",
            domain.len(),
            params.code_length()
        );
        Self::finish_new(
            PreparedGeometry::from_binary_domain(domain)?,
            params,
            limits,
            RootConfig::binary(),
        )
    }

    /// Construct a decoder over multiplicative NTT coset `x_i = shift * omega^i`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`], [`Error::ResourceLimit`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `shift.is_zero()` or `plan.size() != params.code_length()`.
    #[track_caller]
    pub fn new_ntt(
        plan: NttPlan<F>,
        shift: Elem<F>,
        params: GsParams,
        limits: Limits,
    ) -> Result<Self, Error> {
        assert_eq!(
            plan.size(),
            params.code_length(),
            "gs::Decoder::new_ntt: plan size {} does not match params code_length {}",
            plan.size(),
            params.code_length()
        );
        Self::finish_new(
            PreparedGeometry::from_ntt(plan, shift)?,
            params,
            limits,
            RootConfig::generic(),
        )
    }

    fn finish_new(
        geometry: PreparedGeometry<F>,
        params: GsParams,
        limits: Limits,
        root_config: RootConfig<F>,
    ) -> Result<Self, Error> {
        let bounds = params.bounds();
        let constraints = checked_mul(
            params.code_length(),
            checked_triangular(params.multiplicity(), "gs constraints")?,
            "gs constraints",
        )?;
        let resources = validate_limits_and_resources(
            params.multiplicity(),
            bounds,
            constraints,
            F::BYTES,
            params.code_length(),
            limits,
        )?;
        let reencode = if params.dimension() < params.code_length() && params.multiplicity() >= 1 {
            Some(PreparedUniformReencode::new(
                &geometry,
                params.dimension(),
                params.multiplicity(),
                params.y_degree(),
            )?)
        } else {
            None
        };
        Ok(Self {
            geometry,
            params,
            limits,
            resources,
            root_config,
            reencode,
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

    /// Configured base GS parameters.
    #[must_use]
    pub const fn params(&self) -> GsParams {
        self.params
    }

    /// Evaluation domain points in coordinate order.
    #[must_use]
    pub fn points(&self) -> &[Elem<F>] {
        self.geometry.points()
    }

    /// Checked resource estimate for full-support decoding under [`Self::params`].
    #[must_use]
    pub const fn resources(&self) -> Resources {
        self.resources
    }

    /// Allocate a pre-warmed reusable [`Workspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if workspace allocation fails.
    pub fn workspace(&self) -> Result<Workspace<F>, Error> {
        Workspace::new()
    }

    /// Allocate a reusable [`CandidateList`] sized for [`Self::params`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        CandidateList::with_capacity(self.params.y_degree(), self.params.dimension())
    }

    /// Decode one received word `received` into `output`, reusing `workspace`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on resource limit violation or allocation failure.
    ///
    /// # Panics
    ///
    /// Panics if `received.len() != self.points().len()`.
    #[track_caller]
    pub fn decode_into(
        &self,
        received: &[Elem<F>],
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<Report, Error> {
        self.decode_with_route_into(received, workspace, output, None)
    }

    #[track_caller]
    pub(crate) fn decode_with_route_into(
        &self,
        received: &[Elem<F>],
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
        forced_route: Option<InterpolationRoute>,
    ) -> Result<Report, Error> {
        let n = self.geometry.len();
        assert_eq!(
            received.len(),
            n,
            "gs::Decoder::decode_into: received length {} does not match domain length {n}",
            received.len()
        );
        let (weighted_degree, did_reencode) =
            self.interpolate_full_support(received, workspace, forced_route)?;

        let k = self.params.dimension();
        extract_roots_into(
            &self.root_config,
            &workspace.row_bank,
            k - 1,
            self.limits,
            &mut workspace.roots,
        )?;
        let num_roots = workspace.roots.output.len();
        if did_reencode {
            unshift_roots(
                &workspace.roots.output,
                &workspace.shift_poly,
                &mut workspace.shifted_roots,
            )?;
        }
        let kept = self.score_and_commit_hard(
            received,
            self.params.radius(),
            None,
            did_reencode,
            workspace,
            output,
        )?;

        Ok(Report::new(
            self.params,
            n,
            0,
            weighted_degree,
            num_roots,
            kept,
        ))
    }

    fn interpolate_full_support(
        &self,
        received: &[Elem<F>],
        workspace: &mut Workspace<F>,
        forced_route: Option<InterpolationRoute>,
    ) -> Result<(usize, bool), Error> {
        let n = self.geometry.len();
        let bounds = self.params.bounds();
        let s = self.params.multiplicity();
        let k = self.params.dimension();
        let selected = forced_route.unwrap_or_else(|| {
            select_uniform_route(UniformCostKey {
                code_length: n,
                dimension: k,
                multiplicity: s,
                y_degree: self.params.y_degree(),
                has_structured_domain: self.geometry.has_binary_cap() || self.geometry.is_ntt(),
                can_reencode: self.reencode.is_some(),
            })
        });

        let (weighted_degree, did_reencode) = match selected {
            InterpolationRoute::UniformReencode => {
                if let Some(prepared) = self.reencode.as_ref() {
                    let deg = interpolate_uniform_reencode_into(
                        prepared,
                        &self.geometry,
                        &mut workspace.geometry,
                        received,
                        bounds,
                        &mut workspace.reencode,
                        &mut workspace.row_bank,
                        &mut workspace.shift_poly,
                    )?;
                    (deg, true)
                } else {
                    let deg = interpolate_uniform_module_into(
                        &self.geometry,
                        &mut workspace.geometry,
                        received,
                        s,
                        bounds,
                        &mut workspace.module,
                        &mut workspace.row_bank,
                    )?;
                    (deg, false)
                }
            }
            InterpolationRoute::Module => {
                let deg = interpolate_uniform_module_into(
                    &self.geometry,
                    &mut workspace.geometry,
                    received,
                    s,
                    bounds,
                    &mut workspace.module,
                    &mut workspace.row_bank,
                )?;
                (deg, false)
            }
            InterpolationRoute::Koetter => {
                let deg = interpolate_koetter_uniform_into(
                    self.geometry.points(),
                    received,
                    s,
                    bounds,
                    &mut workspace.koetter,
                    &mut workspace.row_bank,
                )?;
                (deg, false)
            }
            InterpolationRoute::FactoredKvReencode => {
                panic!("gs::Decoder does not use FactoredKvReencode");
            }
        };

        if !did_reencode {
            debug_assert!(
                verify_hasse_uniform(&workspace.row_bank, self.geometry.points(), received, s)
                    .expect("verified uniform GS interpolation geometry")
            );
        }
        Ok((weighted_degree, did_reencode))
    }

    fn score_and_commit_hard(
        &self,
        received: &[Elem<F>],
        radius: usize,
        erased_mask: Option<&[bool]>,
        use_shifted: bool,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<usize, Error> {
        let n = self.geometry.len();
        let k = self.params.dimension();
        let num_roots = workspace.roots.output.len();
        let candidates: &[Polynomial<F>] = if use_shifted {
            &workspace.shifted_roots[..num_roots]
        } else {
            &workspace.roots.output[..num_roots]
        };

        evaluate_candidates_into(
            &self.geometry,
            &mut workspace.geometry,
            candidates,
            k,
            &mut workspace.eval,
        )?;

        workspace.scored_indices.clear();
        workspace.scored_distances.clear();
        reserve_exact_if_needed(
            &mut workspace.scored_indices,
            num_roots,
            "GS candidate index buffer",
        )?;
        reserve_exact_if_needed(
            &mut workspace.scored_distances,
            num_roots,
            "GS candidate distance buffer",
        )?;

        for c_idx in 0..num_roots {
            let evals = &workspace.eval.evals[c_idx * n..(c_idx + 1) * n];
            let distance = match erased_mask {
                Some(mask) => evals
                    .iter()
                    .zip(received.iter())
                    .zip(mask[..n].iter())
                    .filter(|((_, _), erased)| !**erased)
                    .filter(|((eval, recv), _)| eval != recv)
                    .count(),
                None => score_hard_slice(evals, received),
            };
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

    /// Decode `received` excluding coordinates listed in `erasures`, reusing `workspace`.
    ///
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientSupport`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `received.len() != self.points().len()` or any erasure index is out of bounds or duplicated.
    #[track_caller]
    pub fn decode_erasures_into(
        &self,
        received: &[Elem<F>],
        erasures: &[usize],
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<Report, Error> {
        let n = self.geometry.len();
        assert_eq!(
            received.len(),
            n,
            "gs::Decoder::decode_erasures_into: received length {} does not match domain length {n}",
            received.len()
        );
        validate_erasures(n, erasures);

        if erasures.is_empty() {
            return self.decode_into(received, workspace, output);
        }

        let active = n - erasures.len();
        let k = self.params.dimension();
        if active < k {
            return Err(Error::InsufficientSupport {
                active,
                dimension: k,
            });
        }

        let eff_params = GsParams::search(active, k, self.params.radius(), self.limits)?;
        let bounds = eff_params.bounds();
        let eff_constraints = checked_mul(
            active,
            checked_triangular(eff_params.multiplicity(), "gs erasure constraints")?,
            "gs erasure constraints",
        )?;
        let _eff_resources = validate_limits_and_resources(
            eff_params.multiplicity(),
            bounds,
            eff_constraints,
            F::BYTES,
            active,
            self.limits,
        )?;

        self.collect_active_support(received, erasures, active, workspace)?;

        let s = eff_params.multiplicity();
        let selected = select_uniform_route(UniformCostKey {
            code_length: active,
            dimension: k,
            multiplicity: s,
            y_degree: eff_params.y_degree(),
            has_structured_domain: false,
            can_reencode: k < active && s >= 1,
        });
        self.decode_erasures_with_route_inner(
            received, erasures, active, eff_params, selected, workspace, output,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    #[cfg_attr(not(test), allow(clippy::needless_pass_by_value))]
    pub(crate) fn decode_erasures_with_route_inner(
        &self,
        received: &[Elem<F>],
        erasures: &[usize],
        active: usize,
        eff_params: GsParams,
        selected: InterpolationRoute,
        workspace: &mut Workspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<Report, Error> {
        let k = self.params.dimension();
        let s = eff_params.multiplicity();
        let bounds = eff_params.bounds();

        let (weighted_degree, did_reencode) = match selected {
            InterpolationRoute::UniformReencode if k < active && s >= 1 => {
                self.prepare_erasure_vanishing(erasures, active, workspace)?;
                interpolate_newton_scratch(
                    &mut workspace.reencode.erasure_r,
                    &workspace.active_points,
                    &workspace.active_received,
                    &mut workspace.reencode.erasure_newton,
                )?;
                workspace.reencode.erasure_psi.set_zero();
                workspace
                    .reencode
                    .erasure_psi
                    .set_coefficient(0, Elem::<F>::ONE)?;
                for &pt in &workspace.active_points[..k] {
                    multiply_x_minus_in_place(
                        &mut workspace.reencode.erasure_psi,
                        pt,
                        &mut workspace.reencode.erasure_temp,
                    )?;
                }
                workspace.reencode.erasure_vanishing.div_rem_into(
                    &workspace.reencode.erasure_psi,
                    &mut workspace.reencode.erasure_g_rem,
                    &mut workspace.reencode.erasure_rem,
                )?;
                debug_assert!(workspace.reencode.erasure_rem.is_zero());
                let max_psi_power = s.max(eff_params.y_degree().saturating_sub(s));
                build_power_table_into(
                    &workspace.reencode.erasure_psi,
                    max_psi_power,
                    &mut workspace.reencode.erasure_psi_powers,
                    "erasure re-encoding psi powers",
                )?;
                build_power_table_into(
                    &workspace.reencode.erasure_g_rem,
                    s,
                    &mut workspace.reencode.erasure_g_rem_powers,
                    "erasure re-encoding g_rem powers",
                )?;
                let deg = interpolate_uniform_reencode_active_into(
                    active,
                    k,
                    s,
                    max_psi_power,
                    bounds,
                    &mut workspace.reencode,
                    &mut workspace.row_bank,
                    &mut workspace.shift_poly,
                )?;
                (deg, true)
            }
            InterpolationRoute::Module | InterpolationRoute::UniformReencode => {
                self.prepare_erasure_vanishing(erasures, active, workspace)?;
                interpolate_newton_scratch(
                    &mut workspace.reencode.erasure_r,
                    &workspace.active_points,
                    &workspace.active_received,
                    &mut workspace.reencode.erasure_newton,
                )?;
                let deg = interpolate_uniform_module_raw_into(
                    &workspace.active_points,
                    &workspace.active_received,
                    &workspace.reencode.erasure_vanishing,
                    &workspace.reencode.erasure_r,
                    s,
                    bounds,
                    &mut workspace.module,
                    &mut workspace.row_bank,
                )?;
                (deg, false)
            }
            InterpolationRoute::Koetter => {
                let deg = interpolate_koetter_uniform_into(
                    &workspace.active_points,
                    &workspace.active_received,
                    s,
                    bounds,
                    &mut workspace.koetter,
                    &mut workspace.row_bank,
                )?;
                (deg, false)
            }
            InterpolationRoute::FactoredKvReencode => {
                panic!("gs::Decoder does not use FactoredKvReencode");
            }
        };

        if !did_reencode {
            debug_assert!(
                verify_hasse_uniform(
                    &workspace.row_bank,
                    &workspace.active_points,
                    &workspace.active_received,
                    s,
                )
                .expect("verified punctured GS interpolation geometry")
            );
        }

        extract_roots_into(
            &self.root_config,
            &workspace.row_bank,
            k - 1,
            self.limits,
            &mut workspace.roots,
        )?;
        let num_roots = workspace.roots.output.len();
        if did_reencode {
            unshift_roots(
                &workspace.roots.output,
                &workspace.shift_poly,
                &mut workspace.shifted_roots,
            )?;
        }
        let mut mask = core::mem::take(&mut workspace.erased_mask);
        let commit_res = self.score_and_commit_hard(
            received,
            eff_params.radius(),
            Some(&mask),
            did_reencode,
            workspace,
            output,
        );
        core::mem::swap(&mut workspace.erased_mask, &mut mask);
        let kept = commit_res?;

        Ok(Report::new(
            eff_params,
            active,
            erasures.len(),
            weighted_degree,
            num_roots,
            kept,
        ))
    }

    fn prepare_erasure_vanishing(
        &self,
        erasures: &[usize],
        active: usize,
        workspace: &mut Workspace<F>,
    ) -> Result<(), Error> {
        if erasures.len() <= active {
            workspace.reencode.erasure_psi.set_zero();
            workspace
                .reencode
                .erasure_psi
                .set_coefficient(0, Elem::<F>::ONE)?;
            let all_points = self.geometry.points();
            for &pos in erasures {
                multiply_x_minus_in_place(
                    &mut workspace.reencode.erasure_psi,
                    all_points[pos],
                    &mut workspace.reencode.erasure_temp,
                )?;
            }
            self.geometry.vanishing().div_rem_into(
                &workspace.reencode.erasure_psi,
                &mut workspace.reencode.erasure_vanishing,
                &mut workspace.reencode.erasure_rem,
            )?;
            debug_assert!(workspace.reencode.erasure_rem.is_zero());
        } else {
            workspace.reencode.erasure_vanishing.set_zero();
            workspace
                .reencode
                .erasure_vanishing
                .set_coefficient(0, Elem::<F>::ONE)?;
            for &pt in &workspace.active_points {
                multiply_x_minus_in_place(
                    &mut workspace.reencode.erasure_vanishing,
                    pt,
                    &mut workspace.reencode.erasure_temp,
                )?;
            }
        }
        Ok(())
    }

    fn collect_active_support(
        &self,
        received: &[Elem<F>],
        erasures: &[usize],
        active: usize,
        workspace: &mut Workspace<F>,
    ) -> Result<(), Error> {
        let n = self.geometry.len();
        ensure_vec_len(&mut workspace.erased_mask, n, false, "GS erasure mask")?;
        workspace.erased_mask[..n].fill(false);
        for &pos in erasures {
            workspace.erased_mask[pos] = true;
        }
        workspace.active_points.clear();
        workspace.active_received.clear();
        reserve_exact_if_needed(
            &mut workspace.active_points,
            active,
            "GS active domain points",
        )?;
        reserve_exact_if_needed(
            &mut workspace.active_received,
            active,
            "GS active received symbols",
        )?;
        let all_points = self.geometry.points();
        for idx in 0..n {
            if !workspace.erased_mask[idx] {
                workspace.active_points.push(all_points[idx]);
                workspace.active_received.push(received[idx]);
            }
        }
        Ok(())
    }

    /// Decode a batch of received frames sequentially into caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if `inputs`, `workspaces`, `outputs`, and `results` have differing lengths or any
    /// frame length differs from `self.points().len()`.
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        inputs: &[&[Elem<F>]],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<Report, Error>],
    ) {
        let n = self.geometry.len();
        validate_batch_slices(
            "gs::Decoder::decode_batch_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.len(),
                    n,
                    "gs::Decoder::decode_batch_into: input[{idx}] length {} does not match domain length {n}",
                    frame.len()
                );
            },
        );
        run_batch_seq(inputs, workspaces, outputs, results, |frame, ws, out| {
            self.decode_into(frame, ws, out)
        });
    }

    /// Decode a batch of received frames across threads into caller-owned slots.
    ///
    /// # Panics
    ///
    /// Panics if `inputs`, `workspaces`, `outputs`, and `results` have differing lengths or any
    /// frame length differs from `self.points().len()`.
    #[cfg(feature = "parallel")]
    #[track_caller]
    pub fn decode_batch_par_into(
        &self,
        inputs: &[&[Elem<F>]],
        workspaces: &mut [Workspace<F>],
        outputs: &mut [CandidateList<F>],
        results: &mut [Result<Report, Error>],
    ) where
        F: Send + Sync,
    {
        let n = self.geometry.len();
        validate_batch_slices(
            "gs::Decoder::decode_batch_par_into",
            inputs,
            workspaces,
            outputs,
            results,
            |idx, frame| {
                assert_eq!(
                    frame.len(),
                    n,
                    "gs::Decoder::decode_batch_par_into: input[{idx}] length {} does not match domain length {n}",
                    frame.len()
                );
            },
        );
        run_batch_par(inputs, workspaces, outputs, results, |frame, ws, out| {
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
            "GS unshifted roots",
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

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use butterfly_fft::ntt::NttPlan;
    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::{Goldilocks, Mersenne31};
    use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
    use poly_ring::eval::EvaluationDomain;
    use poly_ring::poly::Polynomial;

    use super::*;
    use crate::params::Limits;

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn encode_msg<F: FieldBuffer>(points: &[Elem<F>], msg: &Polynomial<F>) -> Vec<Elem<F>> {
        points.iter().map(|&x| msg.evaluate(x)).collect()
    }

    #[test]
    fn gs_decoder_end_to_end_binary_routes_agree_and_handle_erasures() {
        let domain = EvaluationDomain::<Gf8>::additive_subspace(16).expect("subspace");
        let k = 5usize;
        let radius = 6usize; // Johnson allows t < 16 - sqrt(16*4) = 8 => radius=6 feasible!
        let limits = Limits::new(8, 16, 4096, 1_000_000, 4_000_000, 100_000, 32);
        let params = GsParams::search(16, k, radius, limits).expect("params");
        let decoder = Decoder::new_binary(domain, params, limits)
            .expect("decoder")
            .with_candidate_order(CandidateOrder::Distance);

        assert_eq!(decoder.params(), params);
        assert_eq!(decoder.points().len(), 16);
        assert_eq!(decoder.resources().max_candidates(), params.y_degree());

        let msg = Polynomial::<Gf8>::from_coefficients(&[
            Elem::<Gf8>::from_index(3).unwrap(),
            Elem::<Gf8>::from_index(7).unwrap(),
            Elem::<Gf8>::from_index(19).unwrap(),
            Elem::<Gf8>::from_index(2).unwrap(),
            Elem::<Gf8>::from_index(11).unwrap(),
        ])
        .unwrap();
        let codeword = encode_msg(decoder.points(), &msg);
        let mut received = codeword.clone();
        for pos in [0usize, 3, 5, 8, 11, 14] {
            received[pos] = received[pos].add(Elem::<Gf8>::ONE);
        }

        let mut ws = decoder.workspace().expect("ws");
        let mut list = decoder.candidate_list().expect("list");
        let report = decoder
            .decode_into(&received, &mut ws, &mut list)
            .expect("decode");
        assert!(report.candidates() >= 1);
        assert!(list.iter().any(|c| c.polynomial() == &msg));
        assert_eq!(list.get(0).expect("first").polynomial(), &msg);

        // Compare forced Koetter, Module, UniformReencode on the same word.
        let mut list_k = decoder.candidate_list().expect("list");
        let mut list_m = decoder.candidate_list().expect("list");
        let mut list_r = decoder.candidate_list().expect("list");
        decoder
            .decode_with_route_into(
                &received,
                &mut ws,
                &mut list_k,
                Some(InterpolationRoute::Koetter),
            )
            .expect("koetter");
        decoder
            .decode_with_route_into(
                &received,
                &mut ws,
                &mut list_m,
                Some(InterpolationRoute::Module),
            )
            .expect("module");
        decoder
            .decode_with_route_into(
                &received,
                &mut ws,
                &mut list_r,
                Some(InterpolationRoute::UniformReencode),
            )
            .expect("reencode");
        let collect = |l: &CandidateList<Gf8>| -> Vec<Polynomial<Gf8>> {
            l.iter().map(|c| c.polynomial().clone()).collect()
        };
        assert_eq!(collect(&list_k), collect(&list_m));
        assert_eq!(collect(&list_k), collect(&list_r));

        // Erasures: erase 2 corrupted coordinates + 1 clean, reduce errors to 4 -> radius 4 feasible.
        let dec_erase = Decoder::new_binary(
            EvaluationDomain::<Gf8>::additive_subspace(16).expect("subspace"),
            GsParams::search(16, k, 4, limits).expect("params"),
            limits,
        )
        .expect("decoder");
        let er_report = dec_erase
            .decode_erasures_into(&received, &[0, 3, 7], &mut ws, &mut list)
            .expect("erasures");
        assert_eq!(er_report.active(), 13);
        assert_eq!(er_report.erasures(), 3);
        assert!(list.iter().any(|c| c.polynomial() == &msg));

        // Empty erasures matches direct decode; excessive erasures return InsufficientSupport.
        let er_empty = dec_erase
            .decode_erasures_into(&codeword, &[], &mut ws, &mut list)
            .expect("empty erasures");
        assert_eq!(er_empty.erasures(), 0);
        assert_eq!(list.get(0).unwrap().polynomial(), &msg);

        let err = dec_erase
            .decode_erasures_into(&received, &(0..12).collect::<Vec<_>>(), &mut ws, &mut list)
            .expect_err("insufficient support");
        assert!(matches!(
            err,
            Error::InsufficientSupport {
                active: 4,
                dimension: 5
            }
        ));
    }

    #[test]
    fn gs_decoder_prime_arbitrary_and_ntt_coset_roundtrip() {
        let points: Vec<_> = (0..12u32).map(Elem::<Mersenne31>::from_raw).collect();
        let domain = EvaluationDomain::<Mersenne31>::arbitrary(points).expect("m31 domain");
        let limits = Limits::new(8, 16, 4096, 1_000_000, 4_000_000, 100_000, 32);
        let params = GsParams::search(12, 4, 4, limits).expect("params");
        let decoder = Decoder::new(domain, params, limits).expect("m31 decoder");

        let msg = Polynomial::<Mersenne31>::from_coefficients(&[
            Elem::<Mersenne31>::from_raw(5),
            Elem::<Mersenne31>::from_raw(19),
            Elem::<Mersenne31>::from_raw(3),
            Elem::<Mersenne31>::from_raw(42),
        ])
        .unwrap();
        let mut received = encode_msg(decoder.points(), &msg);
        for pos in [1usize, 4, 7, 10] {
            received[pos] = received[pos].add(Elem::<Mersenne31>::from_raw(9));
        }

        let mut ws = decoder.workspace().expect("ws");
        let mut list = decoder.candidate_list().expect("list");
        let report = decoder
            .decode_into(&received, &mut ws, &mut list)
            .expect("m31 decode");
        assert!(report.candidates() >= 1);
        assert!(list.iter().any(|c| c.polynomial() == &msg));

        // Goldilocks NTT coset
        let plan = NttPlan::<Goldilocks>::new(16);
        let shift = Elem::<Goldilocks>::from_raw(7);
        let g_params = GsParams::search(16, 4, 6, limits).expect("goldilocks params");
        let g_dec = Decoder::new_ntt(plan, shift, g_params, limits).expect("ntt decoder");
        let g_msg = Polynomial::<Goldilocks>::from_coefficients(&[
            Elem::<Goldilocks>::from_raw(11),
            Elem::<Goldilocks>::from_raw(2),
            Elem::<Goldilocks>::from_raw(8),
            Elem::<Goldilocks>::from_raw(1),
        ])
        .unwrap();
        let mut g_recv = encode_msg(g_dec.points(), &g_msg);
        for pos in [0usize, 2, 5, 8, 11, 15] {
            g_recv[pos] = g_recv[pos].add(Elem::<Goldilocks>::from_raw(55));
        }
        let mut g_ws = g_dec.workspace().expect("g_ws");
        let mut g_list = g_dec.candidate_list().expect("g_list");
        g_dec
            .decode_into(&g_recv, &mut g_ws, &mut g_list)
            .expect("ntt decode");
        assert!(g_list.iter().any(|c| c.polynomial() == &g_msg));

        // Batch sequential (and parallel if enabled)
        let inputs: Vec<&[Elem<Goldilocks>]> = vec![&g_recv, &g_recv];
        let mut wss = vec![g_dec.workspace().unwrap(), g_dec.workspace().unwrap()];
        let mut outs = vec![
            g_dec.candidate_list().unwrap(),
            g_dec.candidate_list().unwrap(),
        ];
        let mut res = vec![
            Ok(g_dec.decode_into(&g_recv, &mut g_ws, &mut g_list).unwrap()),
            Ok(Report::new(g_params, 0, 0, 0, 0, 0)),
        ];
        g_dec.decode_batch_into(&inputs, &mut wss, &mut outs, &mut res);
        for (slot, out) in res.iter().zip(outs.iter()) {
            assert!(slot.is_ok());
            assert!(out.iter().any(|c| c.polynomial() == &g_msg));
        }
        #[cfg(feature = "parallel")]
        {
            g_dec.decode_batch_par_into(&inputs, &mut wss, &mut outs, &mut res);
            for (slot, out) in res.iter().zip(outs.iter()) {
                assert!(slot.is_ok());
                assert!(out.iter().any(|c| c.polynomial() == &g_msg));
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn gs_erasure_routes_agree_across_koetter_module_and_reencode() {
        let limits = Limits::new(12, 16, 16_384, 2_000_000, 8_000_000, 100_000, 32);

        // 1. active = 20, k = 6, radius = 9 -> forces s >= 2, UniformReencode selected.
        let dom24 = EvaluationDomain::<Gf8>::arbitrary(
            (1..=24u128)
                .map(|i| Elem::<Gf8>::from_index(i).unwrap())
                .collect(),
        )
        .unwrap();
        let params24 = GsParams::search(24, 6, 9, limits).unwrap();
        let dec24 = Decoder::new_binary(dom24, params24, limits)
            .unwrap()
            .with_candidate_order(CandidateOrder::Distance);
        let msg6 = Polynomial::<Gf8>::from_coefficients(
            &(0..6u128)
                .map(|i| Elem::<Gf8>::from_index(i * 17 + 3).unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut rx24 = encode_msg(dec24.points(), &msg6);
        for pos in [1usize, 3, 5, 7, 9, 11, 13, 15, 17] {
            rx24[pos] = rx24[pos].add(Elem::<Gf8>::ONE);
        }
        let erasures4 = [0usize, 6, 12, 23];
        let active20 = 20usize;
        let eff20 = GsParams::search(active20, 6, 9, limits).unwrap();
        assert_eq!(
            select_uniform_route(UniformCostKey {
                code_length: active20,
                dimension: 6,
                multiplicity: eff20.multiplicity(),
                y_degree: eff20.y_degree(),
                has_structured_domain: false,
                can_reencode: true,
            }),
            InterpolationRoute::UniformReencode
        );

        let mut ws = dec24.workspace().unwrap();
        let mut lists = [
            dec24.candidate_list().unwrap(),
            dec24.candidate_list().unwrap(),
            dec24.candidate_list().unwrap(),
            dec24.candidate_list().unwrap(),
        ];
        dec24
            .decode_erasures_into(&rx24, &erasures4, &mut ws, &mut lists[0])
            .unwrap();
        for (idx, route) in [
            InterpolationRoute::Koetter,
            InterpolationRoute::Module,
            InterpolationRoute::UniformReencode,
        ]
        .into_iter()
        .enumerate()
        {
            dec24
                .collect_active_support(&rx24, &erasures4, active20, &mut ws)
                .unwrap();
            dec24
                .decode_erasures_with_route_inner(
                    &rx24,
                    &erasures4,
                    active20,
                    eff20,
                    route,
                    &mut ws,
                    &mut lists[idx + 1],
                )
                .unwrap();
        }
        let snap = |l: &CandidateList<Gf8>| -> Vec<Polynomial<Gf8>> {
            l.iter().map(|c| c.polynomial().clone()).collect()
        };
        let expected = snap(&lists[0]);
        assert!(expected.contains(&msg6));
        assert_eq!(snap(&lists[1]), expected);
        assert_eq!(snap(&lists[2]), expected);
        assert_eq!(snap(&lists[3]), expected);

        // 2. Large erasure count (`erasures.len() > active`) exercising direct active vanishing build.
        let erasures_many: Vec<usize> = (10..24).collect();
        let active_many = 10usize;
        let msg6_clean = encode_msg(dec24.points(), &msg6);
        let dec_many = Decoder::new_binary(
            EvaluationDomain::<Gf8>::arbitrary(
                (1..=24u128)
                    .map(|i| Elem::<Gf8>::from_index(i).unwrap())
                    .collect(),
            )
            .unwrap(),
            GsParams::search(24, 6, 1, limits).unwrap(),
            limits,
        )
        .unwrap();
        let eff_many = GsParams::search(active_many, 6, 1, limits).unwrap();
        let mut list_many = dec_many.candidate_list().unwrap();
        dec_many
            .collect_active_support(&msg6_clean, &erasures_many, active_many, &mut ws)
            .unwrap();
        dec_many
            .decode_erasures_with_route_inner(
                &msg6_clean,
                &erasures_many,
                active_many,
                eff_many,
                InterpolationRoute::Module,
                &mut ws,
                &mut list_many,
            )
            .unwrap();
        assert!(list_many.iter().any(|c| c.polynomial() == &msg6));
    }
}
