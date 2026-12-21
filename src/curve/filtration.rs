//! Pinned-anchor curve filtration `B_Delta`, fixed-divisor spaces `L(B - jG)`,
//! local trivialization jet tables, and active-submatrix kernel-only interpolation.

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use funcfield::divisor::Divisor;
use funcfield::params::Limits as FuncFieldLimits;
use funcfield::place::{ExpansionWorkspace, RationalPlace};
use funcfield::space::RiemannRochSpace;
use gfm::dense::{Matrix, Ple};
use poly_ring::poly::binomial;

use crate::curve::geometry::{Geometry, select_anchor};
use crate::curve::params::Bounds;
use crate::curve::workspace::WorkspaceCore;
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul};
use crate::interpolation::MatrixView;
use crate::params::Limits;

#[derive(Clone, Debug)]
pub(crate) enum FiltrationMode<F: FieldBuffer> {
    PinnedAnchor {
        anchor: RationalPlace<F>,
        anchor_in_support: bool,
        base_divisor: Divisor<F>,
        base_degree: usize,
        max_degree_bound: usize,
    },
    FixedDivisor {
        divisor: Divisor<F>,
        degree: usize,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FiltrationColumn {
    pub(crate) weight: usize,
    pub(crate) y_power: usize,
    /// When `adapt_offset` is `None`, this column directly represents canonical
    /// basis function `basis_index` of `spaces[y_power]`.
    /// When `Some(off)`, `adapt_coeffs[off..off + spaces[y_power].dimension()]`
    /// gives the linear combination of canonical basis functions of `spaces[y_power]`.
    pub(crate) basis_index: usize,
    pub(crate) adapt_offset: Option<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedFiltration<F: FieldBuffer> {
    mode: FiltrationMode<F>,
    code_length: usize,
    max_y_degree: usize,
    max_multiplicity: usize,
    spaces: Vec<RiemannRochSpace<F>>,
    cols: Vec<FiltrationColumn>,
    adapt_coeffs: Vec<Elem<F>>,
    /// Cached local jets at `P_0 = places[0]` laid out as `jets_p0[idx * total_cols + col]`.
    jets_p0: Vec<Elem<F>>,
    /// Cached local jets at `P_i` (`1 <= i < n`) laid out as
    /// `jets_other[((i - 1) * span_other + u) * total_cols + col]`.
    jets_other: Vec<Elem<F>>,
    span_other: usize,
    /// Precomputed `binomial::<F>(j, v)` table for `0 <= v <= j <= max_y_degree`.
    binom_table: Vec<Elem<F>>,
    binom_stride: usize,
}

#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_field_names)]
pub(crate) struct SolvedInterpolant {
    pub(crate) effective_degree: usize,
    pub(crate) certified_degree: usize,
    pub(crate) actual_y_degree: usize,
}

impl<F: FieldBuffer> PreparedFiltration<F> {
    pub(crate) fn new_pinned(
        geometry: &Geometry<F>,
        max_bounds: Bounds,
        max_multiplicity: usize,
        include_root_precision: bool,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        let (anchor, anchor_in_support) = select_anchor(geometry)?;
        let g = geometry.divisor();
        let d_g = geometry.divisor_degree();
        let max_y = max_bounds.y_degree();
        let max_d = max_bounds.degree_bound();

        let j_star = max_d.checked_div(d_g).map_or(0, |q| max_y.min(q));
        let base_degree = checked_mul(j_star, d_g, "curve base divisor degree")?;
        let j_star_i64 = to_i64(j_star, "curve base divisor multiplier")?;
        let base_divisor = g.scale(j_star_i64).map_err(Error::from_funcfield)?;

        let anchor_mult = to_i64(max_d - base_degree, "curve filtration anchor shift")?;
        let top_divisor = base_divisor
            .add(&Divisor::from_place(
                anchor.clone().into_place(),
                anchor_mult,
            ))
            .map_err(Error::from_funcfield)?;

        let span_p0 = if anchor_in_support {
            checked_add(
                max_d,
                max_multiplicity.max(1),
                "curve anchor-in-support jet span",
            )?
        } else if include_root_precision {
            let root_span = checked_add(max_d, 1, "curve root lifting precision")?;
            max_multiplicity.max(root_span)
        } else {
            max_multiplicity
        };
        let span_other = max_multiplicity;

        let mode = FiltrationMode::PinnedAnchor {
            anchor,
            anchor_in_support,
            base_divisor,
            base_degree,
            max_degree_bound: max_d,
        };
        Self::build(
            geometry,
            mode,
            &top_divisor,
            max_y,
            max_multiplicity,
            span_p0,
            span_other,
            limits,
            ff_limits,
        )
    }

    pub(crate) fn new_fixed(
        geometry: &Geometry<F>,
        divisor: Divisor<F>,
        max_y_degree: usize,
        max_multiplicity: usize,
        include_root_precision: bool,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        if !geometry.field().owns_divisor(&divisor) {
            return Err(Error::InvalidCurveGeometry {
                reason: "target divisor belongs to a different function field",
            });
        }
        let deg_i64 = divisor.degree().map_err(Error::from_funcfield)?;
        let degree = usize::try_from(deg_i64).map_err(|_| Error::InvalidCurveGeometry {
            reason: "target divisor degree must be nonnegative",
        })?;

        let span_p0 = if include_root_precision {
            let root_span = degree.checked_add(1).ok_or(Error::GeometryOverflow {
                resource: "curve root lifting precision",
            })?;
            max_multiplicity.max(root_span)
        } else {
            max_multiplicity
        };
        let span_other = max_multiplicity;

        let top_divisor = divisor.clone();
        let mode = FiltrationMode::FixedDivisor { divisor, degree };
        Self::build(
            geometry,
            mode,
            &top_divisor,
            max_y_degree,
            max_multiplicity,
            span_p0,
            span_other,
            limits,
            ff_limits,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn build(
        geometry: &Geometry<F>,
        mode: FiltrationMode<F>,
        top_divisor: &Divisor<F>,
        max_y_degree: usize,
        max_multiplicity: usize,
        span_p0: usize,
        span_other: usize,
        limits: Limits,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        if span_p0 > ff_limits.max_precision() {
            return Err(Error::ResourceLimit {
                resource: "precision",
                required: span_p0,
                limit: ff_limits.max_precision(),
            });
        }
        if span_other > ff_limits.max_precision() {
            return Err(Error::ResourceLimit {
                resource: "precision",
                required: span_other,
                limit: ff_limits.max_precision(),
            });
        }

        let field = geometry.field();
        let g = geometry.divisor();
        let code_length = geometry.code_length();

        let anchor_param = match &mode {
            FiltrationMode::PinnedAnchor { anchor, .. } => Some(
                field
                    .canonical_parameter(anchor)
                    .map_err(Error::from_funcfield)?,
            ),
            FiltrationMode::FixedDivisor { .. } => None,
        };

        let mut spaces = Vec::new();
        spaces
            .try_reserve_exact(max_y_degree + 1)
            .map_err(|_| Error::ReserveFailed {
                bytes: (max_y_degree + 1)
                    .saturating_mul(core::mem::size_of::<RiemannRochSpace<F>>()),
            })?;

        let mut cols = Vec::new();
        let mut adapt_coeffs = Vec::new();
        let mut exp_ws = ExpansionWorkspace::<F>::new();

        for j in 0..=max_y_degree {
            let j_i64 = to_i64(j, "curve interpolation y_degree")?;
            let jg = g.scale(j_i64).map_err(Error::from_funcfield)?;
            let layer_divisor = top_divisor.sub(&jg).map_err(Error::from_funcfield)?;
            let space_j = field
                .riemann_roch_space(&layer_divisor, ff_limits)
                .map_err(Error::from_funcfield)?;
            let dim_j = space_j.dimension();

            if dim_j > 0 {
                match &mode {
                    FiltrationMode::PinnedAnchor {
                        anchor,
                        max_degree_bound,
                        ..
                    } => {
                        let a_j = layer_divisor.coefficient(anchor.as_place());
                        let strict_canonical = space_j.anchor_place() == anchor.as_place()
                            && space_j
                                .pole_orders()
                                .windows(2)
                                .all(|pair| pair[0] < pair[1]);
                        if strict_canonical {
                            for (r, &pole_ord) in space_j.pole_orders().iter().enumerate() {
                                let val_a = neg_i64(pole_ord, "anchor valuation")?;
                                let shift_s = add_i64(val_a, a_j, "filtration weight")?;
                                let s_usize = to_usize(shift_s, "filtration weight")?;
                                let weight = max_degree_bound.checked_sub(s_usize).ok_or(
                                    Error::CurveComputationFailed {
                                        reason: "basis function exceeds filtration degree bound",
                                    },
                                )?;
                                cols.push(FiltrationColumn {
                                    weight,
                                    y_power: j,
                                    basis_index: r,
                                    adapt_offset: None,
                                });
                            }
                        } else {
                            let param_a = anchor_param
                                .as_ref()
                                .expect("pinned anchor mode prepares anchor local parameter");
                            let deg_j = to_usize(
                                layer_divisor.degree().map_err(Error::from_funcfield)?,
                                "anchor layer degree",
                            )?;
                            let span_a = checked_add(deg_j, 1, "anchor adaptation precision")?;
                            if span_a > ff_limits.max_precision() {
                                return Err(Error::ResourceLimit {
                                    resource: "precision",
                                    required: span_a,
                                    limit: ff_limits.max_precision(),
                                });
                            }
                            let start_a = neg_i64(a_j, "anchor expansion start")?;
                            let span_a_i64 = to_i64(span_a, "anchor expansion cutoff")?;
                            let raw_cutoff_a =
                                add_i64(start_a, span_a_i64, "anchor expansion cutoff")?;
                            // Ensure cutoff >= 1 so upstream Newton denominator valuation scan
                            // always includes the degree term `T^d` when `start_a < 0`.
                            let eff_cutoff_a = raw_cutoff_a.max(1);
                            let eff_span_a =
                                to_usize(eff_cutoff_a - start_a, "anchor expansion span")?;

                            let total_mat_cols =
                                checked_add(span_a, dim_j, "anchor adaptation matrix")?;
                            let mut mat =
                                Matrix::<F>::zeros(dim_j, total_mat_cols).map_err(|e| {
                                    Error::from_gfm_capacity(e, "anchor adaptation matrix")
                                })?;
                            let mut jet_buf = vec![Elem::<F>::ZERO; eff_span_a];
                            for (m, basis_fn) in space_j.basis().iter().enumerate() {
                                basis_fn
                                    .expand_window_into(
                                        param_a,
                                        start_a,
                                        eff_cutoff_a,
                                        &mut exp_ws,
                                        &mut jet_buf,
                                    )
                                    .map_err(Error::from_funcfield)?;
                                for (s, &val) in jet_buf.iter().take(span_a).enumerate() {
                                    if !val.is_zero() {
                                        mat.set(m, s, val);
                                    }
                                }
                                mat.set(m, span_a + m, Elem::<F>::ONE);
                            }

                            // Constructor-time anchor adaptation needs all `dim_j` basis-change rows.
                            let ple = Ple::decompose(mat);
                            debug_assert_eq!(ple.rank(), dim_j);
                            let mut rref = Matrix::<F>::zeros(dim_j, total_mat_cols)
                                .map_err(|e| Error::from_gfm_capacity(e, "anchor RREF matrix"))?;
                            ple.rref_into(&mut rref);
                            let col_prof = ple.col_rank_profile();
                            for (h, &s_h) in col_prof.iter().enumerate() {
                                let weight = max_degree_bound.checked_sub(s_h).ok_or(
                                    Error::CurveComputationFailed {
                                        reason: "adapted basis exceeds filtration degree bound",
                                    },
                                )?;
                                let off = adapt_coeffs.len();
                                for m in 0..dim_j {
                                    adapt_coeffs.push(rref.get(h, span_a + m));
                                }
                                cols.push(FiltrationColumn {
                                    weight,
                                    y_power: j,
                                    basis_index: h,
                                    adapt_offset: Some(off),
                                });
                            }
                        }
                    }
                    FiltrationMode::FixedDivisor { degree, .. } => {
                        for r in 0..dim_j {
                            cols.push(FiltrationColumn {
                                weight: *degree,
                                y_power: j,
                                basis_index: r,
                                adapt_offset: None,
                            });
                        }
                    }
                }
            }
            spaces.push(space_j);
        }

        // Deterministic canonical column order: ascending (effective_degree, y_power, basis_index).
        cols.sort_unstable_by_key(|c| (c.weight, c.y_power, c.basis_index));
        let total_cols = cols.len();

        // Check memory budgets before materializing jet tables.
        let p0_elems = checked_mul(span_p0, total_cols, "curve P0 jet table")?;
        let other_places = code_length.saturating_sub(1);
        let other_elems = checked_mul(
            checked_mul(other_places, span_other, "curve jet table")?,
            total_cols,
            "curve jet table",
        )?;
        let jet_bytes = checked_mul(
            p0_elems
                .checked_add(other_elems)
                .ok_or(Error::GeometryOverflow {
                    resource: "curve jet table",
                })?,
            F::BYTES,
            "curve jet table",
        )?;
        if jet_bytes > limits.max_coefficient_bytes() {
            return Err(Error::ResourceLimit {
                resource: "coefficient_bytes",
                required: jet_bytes,
                limit: limits.max_coefficient_bytes(),
            });
        }

        let mut jets_p0 = alloc_zero_elems::<F>(p0_elems, "curve P0 jet table")?;
        let mut jets_other = alloc_zero_elems::<F>(other_elems, "curve jet table")?;

        // Populate local jets per place and per y-layer, linearly combining adapted columns.
        let mut raw_layer_jets: Vec<Elem<F>> = Vec::new();
        for (place_idx, (place, param)) in geometry
            .places()
            .iter()
            .zip(geometry.parameters().iter())
            .enumerate()
        {
            let span = if place_idx == 0 { span_p0 } else { span_other };
            if span == 0 || total_cols == 0 {
                continue;
            }
            let b_i = top_divisor.coefficient(place.as_place());
            let start = neg_i64(b_i, "local trivialization start")?;
            let span_i64 = to_i64(span, "local trivialization cutoff")?;
            let raw_cutoff = add_i64(start, span_i64, "local trivialization cutoff")?;
            // Ensure cutoff >= 1 so upstream Newton denominator valuation scan
            // always sees the leading power `T^d` when `start < 0` and `raw_cutoff <= 0`.
            let eff_cutoff = raw_cutoff.max(1);
            let eff_span = to_usize(eff_cutoff - start, "local trivialization span")?;

            for (j, space_j) in spaces.iter().enumerate() {
                let dim_j = space_j.dimension();
                if dim_j == 0 {
                    continue;
                }
                let need = checked_mul(dim_j, eff_span, "layer local jets")?;
                raw_layer_jets.clear();
                raw_layer_jets.resize(need, Elem::<F>::ZERO);
                for (m, basis_fn) in space_j.basis().iter().enumerate() {
                    let dst = &mut raw_layer_jets[m * eff_span..(m + 1) * eff_span];
                    basis_fn
                        .expand_window_into(param, start, eff_cutoff, &mut exp_ws, dst)
                        .map_err(Error::from_funcfield)?;
                }

                for (col_idx, col) in cols.iter().enumerate() {
                    if col.y_power != j {
                        continue;
                    }
                    if let Some(off) = col.adapt_offset {
                        let weights = &adapt_coeffs[off..off + dim_j];
                        for u in 0..span {
                            let mut acc = Elem::<F>::ZERO;
                            for (m, &c) in weights.iter().enumerate() {
                                if !c.is_zero() {
                                    let term = raw_layer_jets[m * eff_span + u];
                                    if !term.is_zero() {
                                        acc = acc.add(c.mul(term));
                                    }
                                }
                            }
                            if place_idx == 0 {
                                jets_p0[u * total_cols + col_idx] = acc;
                            } else {
                                jets_other
                                    [((place_idx - 1) * span_other + u) * total_cols + col_idx] =
                                    acc;
                            }
                        }
                    } else {
                        let src = &raw_layer_jets
                            [col.basis_index * eff_span..col.basis_index * eff_span + span];
                        for (u, &val) in src.iter().enumerate() {
                            if place_idx == 0 {
                                jets_p0[u * total_cols + col_idx] = val;
                            } else {
                                jets_other
                                    [((place_idx - 1) * span_other + u) * total_cols + col_idx] =
                                    val;
                            }
                        }
                    }
                }
            }
        }

        let binom_stride = checked_add(max_y_degree, 1, "curve binomial table")?;
        let binom_elems = checked_mul(binom_stride, binom_stride, "curve binomial table")?;
        let mut binom_table = alloc_zero_elems::<F>(binom_elems, "curve binomial table")?;
        for j in 0..binom_stride {
            for v in 0..=j {
                binom_table[j * binom_stride + v] = binomial::<F>(j, v);
            }
        }

        Ok(Self {
            mode,
            code_length,
            max_y_degree,
            max_multiplicity,
            spaces,
            cols,
            adapt_coeffs,
            jets_p0,
            jets_other,
            span_other,
            binom_table,
            binom_stride,
        })
    }

    #[must_use]
    pub(crate) const fn code_length(&self) -> usize {
        self.code_length
    }

    #[must_use]
    pub(crate) const fn max_y_degree(&self) -> usize {
        self.max_y_degree
    }

    #[must_use]
    pub(crate) const fn max_multiplicity(&self) -> usize {
        self.max_multiplicity
    }

    #[must_use]
    pub(crate) const fn max_degree_bound(&self) -> usize {
        match &self.mode {
            FiltrationMode::PinnedAnchor {
                max_degree_bound, ..
            } => *max_degree_bound,
            FiltrationMode::FixedDivisor { degree, .. } => *degree,
        }
    }

    #[must_use]
    pub(crate) const fn max_bounds(&self) -> Bounds {
        Bounds::new(self.max_y_degree, self.max_degree_bound())
    }

    #[must_use]
    pub(crate) fn total_cols(&self) -> usize {
        self.cols.len()
    }

    #[must_use]
    pub(crate) fn columns(&self) -> &[FiltrationColumn] {
        &self.cols
    }

    #[must_use]
    pub(crate) fn spaces(&self) -> &[RiemannRochSpace<F>] {
        &self.spaces
    }

    #[must_use]
    pub(crate) fn adapt_coeffs(&self) -> &[Elem<F>] {
        &self.adapt_coeffs
    }

    #[must_use]
    pub(crate) const fn is_anchor_in_support(&self) -> bool {
        matches!(
            &self.mode,
            FiltrationMode::PinnedAnchor {
                anchor_in_support: true,
                ..
            }
        )
    }

    #[must_use]
    pub(crate) const fn p0_shift(&self, degree: usize) -> usize {
        match &self.mode {
            FiltrationMode::PinnedAnchor {
                anchor_in_support: true,
                max_degree_bound,
                ..
            } => max_degree_bound.saturating_sub(degree),
            FiltrationMode::PinnedAnchor {
                anchor_in_support: false,
                ..
            }
            | FiltrationMode::FixedDivisor { .. } => 0,
        }
    }

    #[must_use]
    pub(crate) const fn certified_degree_for(
        &self,
        effective_degree: usize,
        active_degree_bound: usize,
    ) -> usize {
        if self.is_anchor_in_support() {
            active_degree_bound
        } else {
            effective_degree
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn jet(&self, place_idx: usize, col_idx: usize, idx: usize) -> Elem<F> {
        let total_cols = self.cols.len();
        if place_idx == 0 {
            self.jets_p0[idx * total_cols + col_idx]
        } else {
            self.jets_other[((place_idx - 1) * self.span_other + idx) * total_cols + col_idx]
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn jet_row(&self, place_idx: usize, idx: usize) -> &[Elem<F>] {
        let total_cols = self.cols.len();
        if place_idx == 0 {
            let start = idx * total_cols;
            &self.jets_p0[start..start + total_cols]
        } else {
            let start = ((place_idx - 1) * self.span_other + idx) * total_cols;
            &self.jets_other[start..start + total_cols]
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn binom(&self, j: usize, v: usize) -> Elem<F> {
        self.binom_table[j * self.binom_stride + v]
    }

    #[must_use]
    pub(crate) fn active_dimension(&self, bounds: Bounds) -> usize {
        let max_y = bounds.y_degree();
        let max_d = bounds.degree_bound();
        self.cols
            .iter()
            .filter(|c| c.y_power <= max_y && c.weight <= max_d)
            .count()
    }

    /// Construct the exact target divisor `B` corresponding to certified degree
    /// `certified_degree`.
    pub(crate) fn divisor_for_degree(&self, certified_degree: usize) -> Result<Divisor<F>, Error> {
        match &self.mode {
            FiltrationMode::FixedDivisor { divisor, .. } => Ok(divisor.clone()),
            FiltrationMode::PinnedAnchor {
                anchor,
                base_divisor,
                base_degree,
                ..
            } => {
                let c_i64 = to_i64(certified_degree, "target divisor degree")?;
                let b_i64 = to_i64(*base_degree, "base divisor degree")?;
                let shift = c_i64 - b_i64;
                base_divisor
                    .add(&Divisor::from_place(anchor.clone().into_place(), shift))
                    .map_err(Error::from_funcfield)
            }
        }
    }

    /// Find the exact minimal `Bounds` within `(max_y_cap, self.max_degree_bound())`
    /// whose actual prepared basis dimension strictly exceeds `constraints`.
    pub(crate) fn minimal_bounds_for_cost(
        &self,
        constraints: usize,
        max_y_cap: usize,
    ) -> Result<Bounds, Error> {
        let y_cap = max_y_cap.min(self.max_y_degree);
        let mut count = 0usize;
        let mut chosen_deg = None;
        for col in &self.cols {
            if col.y_power <= y_cap {
                count += 1;
                if count > constraints {
                    chosen_deg = Some(col.weight);
                    break;
                }
            }
        }
        let Some(deg) = chosen_deg else {
            return Err(Error::InsufficientInterpolationSpace {
                monomials: count,
                constraints,
            });
        };

        // Minimize y_degree in 0..=y_cap at `deg`.
        let mut chosen_y = y_cap;
        for candidate_y in 0..=y_cap {
            let dim = self
                .cols
                .iter()
                .take_while(|c| c.weight <= deg)
                .filter(|c| c.y_power <= candidate_y)
                .count();
            if dim > constraints {
                chosen_y = candidate_y;
                break;
            }
        }
        Ok(Bounds::new(chosen_y, deg))
    }

    /// Maximum matrix row count needed for any valid interpolation call capped
    /// by `max_constraints`.
    #[must_use]
    pub(crate) fn max_solver_rows(&self, max_constraints: usize) -> usize {
        self.cols.len().saturating_sub(1).min(max_constraints)
    }

    /// Solve the Hasse linear system for a general `MatrixView` into
    /// `workspace.full_coeffs[0..total_cols]` with zero steady-state allocations.
    pub(crate) fn solve_matrix_into(
        &self,
        matrix: MatrixView<'_, F>,
        bounds: Bounds,
        workspace: &mut WorkspaceCore<F>,
    ) -> Result<SolvedInterpolant, Error> {
        let constraints = matrix.cost();
        self.solve_with_filler(
            constraints,
            bounds,
            workspace,
            |row_target, active_map, active_col_y, shift_0, y_powers, row_y_weights| {
                let mut row_idx = 0usize;
                let max_y = y_powers.len() - 1;
                let cols_len = active_map.len();
                let live_bytes = cols_len * F::BYTES;
                for place_idx in 0..self.code_length {
                    let row = matrix.row(place_idx).expect("validated matrix row");
                    for entry in row {
                        let mult = entry.multiplicity;
                        fill_y_powers(entry.symbol, y_powers);
                        let v_limit = mult.min(max_y + 1);
                        for v in 0..v_limit {
                            fill_row_y_weights(self, v, y_powers, row_y_weights);
                            for u in 0..(mult - v) {
                                let jet_idx = if place_idx == 0 { shift_0 + u } else { u };
                                let jet_row = self.jet_row(place_idx, jet_idx);
                                let dst = &mut row_target.row_mut(row_idx)[..live_bytes];
                                fill_hasse_row(
                                    dst,
                                    jet_row,
                                    active_map,
                                    active_col_y,
                                    row_y_weights,
                                );
                                row_idx += 1;
                            }
                        }
                    }
                }
                debug_assert!(row_idx <= constraints);
                row_idx
            },
        )
    }

    /// Solve the Hasse linear system for uniform multiplicity `mult` over
    /// `received` (skipping coordinates marked `true` in `erased_mask`) with
    /// zero steady-state allocations.
    pub(crate) fn solve_uniform_into(
        &self,
        received: &[Elem<F>],
        erased_mask: Option<&[bool]>,
        mult: usize,
        constraints: usize,
        bounds: Bounds,
        workspace: &mut WorkspaceCore<F>,
    ) -> Result<SolvedInterpolant, Error> {
        self.solve_with_filler(
            constraints,
            bounds,
            workspace,
            |row_target, active_map, active_col_y, shift_0, y_powers, row_y_weights| {
                let mut row_idx = 0usize;
                let max_y = y_powers.len() - 1;
                let v_limit = mult.min(max_y + 1);
                let live_bytes = active_map.len() * F::BYTES;
                for (place_idx, &symbol) in received.iter().enumerate() {
                    if erased_mask.is_some_and(|mask| mask[place_idx]) {
                        continue;
                    }
                    fill_y_powers(symbol, y_powers);
                    for v in 0..v_limit {
                        fill_row_y_weights(self, v, y_powers, row_y_weights);
                        for u in 0..(mult - v) {
                            let jet_idx = if place_idx == 0 { shift_0 + u } else { u };
                            let jet_row = self.jet_row(place_idx, jet_idx);
                            let dst = &mut row_target.row_mut(row_idx)[..live_bytes];
                            fill_hasse_row(dst, jet_row, active_map, active_col_y, row_y_weights);
                            row_idx += 1;
                        }
                    }
                }
                debug_assert!(row_idx <= constraints);
                row_idx
            },
        )
    }

    #[allow(clippy::too_many_lines)]
    fn solve_with_filler(
        &self,
        constraints: usize,
        bounds: Bounds,
        workspace: &mut WorkspaceCore<F>,
        fill_rows: impl Fn(
            &mut MatTarget<'_, '_, F>,
            &[usize],
            &[usize],
            usize,
            &mut [Elem<F>],
            &mut [Elem<F>],
        ) -> usize,
    ) -> Result<SolvedInterpolant, Error> {
        let total_cols = self.cols.len();
        let max_y = bounds.y_degree();
        let max_d = bounds.degree_bound();

        workspace.ensure_interpolation_buffers(total_cols, max_y)?;
        // By pigeonhole principle, the leftmost missing column `c_star` satisfies
        // `c_star <= constraints`, so columns beyond `constraints` never affect it.
        let max_needed_cols = constraints.saturating_add(1);
        let mut active_cols = 0usize;
        workspace.active_cols_map.clear();
        workspace.active_col_y.clear();
        for (idx, col) in self.cols.iter().enumerate() {
            if col.y_power <= max_y && col.weight <= max_d {
                active_cols += 1;
                if workspace.active_cols_map.len() < max_needed_cols {
                    workspace.active_cols_map.push(idx);
                    workspace.active_col_y.push(col.y_power);
                }
            }
        }
        if active_cols <= constraints {
            return Err(Error::InsufficientInterpolationSpace {
                monomials: active_cols,
                constraints,
            });
        }
        let cols_used = workspace.active_cols_map.len();

        workspace.full_coeffs[..total_cols].fill(Elem::<F>::ZERO);
        if constraints == 0 {
            let orig_col = workspace.active_cols_map[0];
            workspace.full_coeffs[orig_col] = Elem::<F>::ONE;
            let effective_degree = self.cols[orig_col].weight;
            let certified_degree = self.certified_degree_for(effective_degree, max_d);
            let actual_y_degree = self.cols[orig_col].y_power;
            return Ok(SolvedInterpolant {
                effective_degree,
                certified_degree,
                actual_y_degree,
            });
        }

        workspace.ensure_ple_shape(constraints, cols_used)?;
        let shift_0 = self.p0_shift(max_d);

        let parts = workspace.solver_parts_mut(max_y + 1, cols_used);
        let used_direct = constraints == parts.ple_cap_rows && cols_used == parts.ple_cap_cols;
        let mut actual_rows = 0usize;
        if used_direct {
            parts.ple.redecompose(|view| {
                let mut target = MatTarget::View(view);
                actual_rows = fill_rows(
                    &mut target,
                    parts.active_map,
                    parts.active_col_y,
                    shift_0,
                    parts.y_powers,
                    parts.row_y_weights,
                );
            });
        } else {
            let mut target = MatTarget::Matrix(parts.fill_mat);
            actual_rows = fill_rows(
                &mut target,
                parts.active_map,
                parts.active_col_y,
                shift_0,
                parts.y_powers,
                parts.row_y_weights,
            );
            if actual_rows > 0 {
                parts
                    .ple
                    .redecompose_rect(parts.fill_mat, actual_rows, cols_used);
            }
        }
        debug_assert!(actual_rows > 0);

        let col_profile = parts.ple.col_rank_profile();
        let c_star = col_profile
            .iter()
            .enumerate()
            .take_while(|&(i, &piv_col)| i == piv_col)
            .count();
        debug_assert!(c_star < cols_used);

        // When `c_star == rank`, `find_pivot` found every pivot in column order without
        // column swaps, so `q_perm` is identity and free index 0 corresponds to `c_star`.
        // When `c_star < rank`, re-factoring the `actual_rows x (c_star + 1)` prefix yields
        // nullity 1 so free index 0 uniquely recovers the minimal-index monic kernel vector.
        let kernel_len = if c_star == parts.ple.rank() {
            cols_used
        } else {
            let prefix_cols = c_star + 1;
            if used_direct {
                let mut target = MatTarget::Matrix(parts.fill_mat);
                let _ = fill_rows(
                    &mut target,
                    &parts.active_map[..prefix_cols],
                    &parts.active_col_y[..prefix_cols],
                    shift_0,
                    parts.y_powers,
                    parts.row_y_weights,
                );
            }
            parts
                .ple
                .redecompose_rect(parts.fill_mat, actual_rows, prefix_cols);
            debug_assert_eq!(parts.ple.rank(), c_star);
            prefix_cols
        };
        parts
            .ple
            .right_kernel_column_into(0, &mut parts.kernel_vec[..kernel_len]);
        debug_assert!(parts.kernel_vec[c_star].is_one());
        debug_assert!(
            parts.kernel_vec[c_star + 1..kernel_len]
                .iter()
                .all(|e| e.is_zero())
        );

        let mut actual_y_degree = 0usize;
        for (dense_col, &orig_col) in parts.active_map.iter().enumerate().take(c_star + 1) {
            let coeff = parts.kernel_vec[dense_col];
            if !coeff.is_zero() {
                parts.full_coeffs[orig_col] = coeff;
                actual_y_degree = actual_y_degree.max(self.cols[orig_col].y_power);
            }
        }

        let effective_degree = self.cols[parts.active_map[c_star]].weight;
        let certified_degree = self.certified_degree_for(effective_degree, max_d);
        Ok(SolvedInterpolant {
            effective_degree,
            certified_degree,
            actual_y_degree,
        })
    }
}

enum MatTarget<'a, 'b, F: FieldBuffer> {
    Matrix(&'a mut Matrix<F>),
    View(&'a mut gfm::dense::ViewMut<'b, F>),
}

impl<F: FieldBuffer> MatTarget<'_, '_, F> {
    #[inline]
    fn row_mut(&mut self, row: usize) -> &mut [u8] {
        match self {
            Self::Matrix(mat) => mat.row_mut(row),
            Self::View(view) => view.row_mut(row),
        }
    }
}

fn fill_y_powers<F: FieldBuffer>(symbol: Elem<F>, out: &mut [Elem<F>]) {
    if out.is_empty() {
        return;
    }
    out[0] = Elem::<F>::ONE;
    for idx in 1..out.len() {
        out[idx] = out[idx - 1].mul(symbol);
    }
}

#[inline]
fn fill_row_y_weights<F: FieldBuffer>(
    filtration: &PreparedFiltration<F>,
    v: usize,
    y_powers: &[Elem<F>],
    out: &mut [Elem<F>],
) {
    out[..v].fill(Elem::<F>::ZERO);
    for j in v..y_powers.len() {
        let binom = filtration.binom(j, v);
        out[j] = if binom.is_zero() {
            Elem::<F>::ZERO
        } else {
            let y_pow = y_powers[j - v];
            if y_pow.is_zero() {
                Elem::<F>::ZERO
            } else {
                binom.mul(y_pow)
            }
        };
    }
}

#[inline]
fn fill_hasse_row<F: FieldBuffer>(
    dst_row: &mut [u8],
    jet_row: &[Elem<F>],
    active_map: &[usize],
    active_col_y: &[usize],
    row_y_weights: &[Elem<F>],
) {
    dst_row.fill(0);
    let elem_bytes = F::BYTES;
    for (dense_col, (&orig_col, &j)) in active_map.iter().zip(active_col_y.iter()).enumerate() {
        let w = row_y_weights[j];
        if w.is_zero() {
            continue;
        }
        let jet_val = jet_row[orig_col];
        if jet_val.is_zero() {
            continue;
        }
        let coeff = w.mul(jet_val);
        if !coeff.is_zero() {
            let off = dense_col * elem_bytes;
            F::encode(&mut dst_row[off..off + elem_bytes], coeff);
        }
    }
}

pub(crate) fn alloc_zero_elems<F: FieldBuffer>(
    count: usize,
    resource: &'static str,
) -> Result<Vec<Elem<F>>, Error> {
    let bytes = checked_mul(count, core::mem::size_of::<Elem<F>>(), resource)?;
    if bytes > isize::MAX as usize {
        return Err(Error::GeometryOverflow { resource });
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(count)
        .map_err(|_| Error::ReserveFailed { bytes })?;
    buf.resize(count, Elem::<F>::ZERO);
    Ok(buf)
}

#[inline]
pub(crate) fn to_i64(val: usize, resource: &'static str) -> Result<i64, Error> {
    i64::try_from(val).map_err(|_| Error::GeometryOverflow { resource })
}

#[inline]
pub(crate) fn to_usize(val: i64, resource: &'static str) -> Result<usize, Error> {
    usize::try_from(val).map_err(|_| Error::GeometryOverflow { resource })
}

#[inline]
pub(crate) fn add_i64(a: i64, b: i64, resource: &'static str) -> Result<i64, Error> {
    a.checked_add(b).ok_or(Error::GeometryOverflow { resource })
}

#[inline]
pub(crate) fn neg_i64(a: i64, resource: &'static str) -> Result<i64, Error> {
    a.checked_neg().ok_or(Error::GeometryOverflow { resource })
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

    #[test]
    fn checked_i64_helpers_and_filtration_edge_errors() {
        assert!(matches!(
            to_i64(usize::MAX, "i64"),
            Err(Error::GeometryOverflow { resource: "i64" })
        ));
        assert!(matches!(
            to_usize(-1, "usize"),
            Err(Error::GeometryOverflow { resource: "usize" })
        ));
        assert!(matches!(
            add_i64(i64::MAX, 1, "add"),
            Err(Error::GeometryOverflow { resource: "add" })
        ));
        assert!(matches!(
            neg_i64(i64::MIN, "neg"),
            Err(Error::GeometryOverflow { resource: "neg" })
        ));

        let ff = FfLimits::new();
        let limits = Limits::new(16, 16, 4096, usize::MAX, usize::MAX, 100_000, 32);
        let h4 = curves::hermitian::<Gf4>(ff).unwrap().into_field();
        let p_inf = h4.infinite_places()[0].clone();
        let places: Vec<_> = h4
            .rational_places(ff)
            .unwrap()
            .into_iter()
            .filter(|p| p.key() != p_inf.key())
            .collect();
        let sp = h4
            .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 3), ff)
            .unwrap();
        let geom = Geometry::new(sp, places, ff).unwrap();
        let filt = PreparedFiltration::new_fixed(
            &geom,
            Divisor::from_place(p_inf.clone(), 6),
            1,
            1,
            false,
            limits,
            ff,
        )
        .unwrap();
        assert_eq!(
            filt.divisor_for_degree(6).unwrap(),
            Divisor::from_place(p_inf, 6)
        );
        assert!(matches!(
            filt.minimal_bounds_for_cost(10_000, 1),
            Err(Error::InsufficientInterpolationSpace { .. })
        ));
        assert!(matches!(
            alloc_zero_elems::<Gf4>(usize::MAX, "huge"),
            Err(Error::GeometryOverflow { resource: "huge" })
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn kernel_only_solver_matches_rref_on_rank_deficient_prefix_and_high_mult() {
        let ff = FfLimits::new();
        let limits = Limits::new(16, 16, 4096, usize::MAX, usize::MAX, 100_000, 32);
        let h4 = curves::hermitian::<Gf4>(ff).unwrap().into_field();
        let p_inf = h4.infinite_places()[0].clone();
        let places: Vec<_> = h4
            .rational_places(ff)
            .unwrap()
            .into_iter()
            .filter(|p| p.key() != p_inf.key())
            .collect();
        let sp = h4
            .riemann_roch_space(&Divisor::from_place(p_inf, 3), ff)
            .unwrap();
        let geom = Geometry::new(sp, places, ff).unwrap();
        let bounds = Bounds::new(2, 12);
        let filt = PreparedFiltration::new_pinned(&geom, bounds, 4, false, limits, ff).unwrap();

        // Check precomputed binomial table matches poly_ring::poly::binomial.
        for j in 0..=filt.max_y_degree() {
            for v in 0..=j {
                assert_eq!(filt.binom(j, v), binomial::<Gf4>(j, v));
            }
        }
        // In char 2, binom(2, 1) == 0 while binom(1, 1) == 1.
        let mut y_pows = vec![Elem::<Gf4>::ZERO; 3];
        let mut row_w = vec![Elem::<Gf4>::ZERO; 3];
        fill_y_powers(Elem::<Gf4>::ZERO, &mut y_pows);
        fill_row_y_weights(&filt, 1, &y_pows, &mut row_w);
        assert_eq!(
            row_w,
            vec![Elem::<Gf4>::ZERO, Elem::<Gf4>::ONE, Elem::<Gf4>::ZERO]
        );

        // Force Case 2 (`c_star < ple.rank()`) on BOTH `used_direct == true` (3x4) and
        // `used_direct == false` (3x4 inside 5x6 capacity): column 1 is dependent on column 0,
        // while columns 2 and 3 are independent pivots (so `col_rank_profile = [0, 2, 3]`, `c_star = 1 < rank = 3`).
        let mut ws = WorkspaceCore::<Gf4>::empty_for_test();
        ws.ensure_interpolation_buffers(4, 2).unwrap();
        let fill_dep_prefix = |target: &mut MatTarget<'_, '_, Gf4>,
                               active_map: &[usize],
                               _active_col_y: &[usize],
                               _shift_0: usize,
                               _y_powers: &mut [Elem<Gf4>],
                               _row_y_weights: &mut [Elem<Gf4>]|
         -> usize {
            let e1 = Elem::<Gf4>::ONE;
            let e2 = Elem::<Gf4>::from_index(2).unwrap();
            let rows: [[Elem<Gf4>; 4]; 3] = [
                [e1, e2, Elem::<Gf4>::ZERO, Elem::<Gf4>::ZERO],
                [Elem::<Gf4>::ZERO, Elem::<Gf4>::ZERO, e1, Elem::<Gf4>::ZERO],
                [Elem::<Gf4>::ZERO, Elem::<Gf4>::ZERO, Elem::<Gf4>::ZERO, e1],
            ];
            let live_bytes = active_map.len() * Gf4::BYTES;
            for (r, src_row) in rows.iter().enumerate() {
                let dst = &mut target.row_mut(r)[..live_bytes];
                dst.fill(0);
                for (dc, &orig) in active_map.iter().enumerate() {
                    let val = src_row[orig];
                    if !val.is_zero() {
                        let off = dc * Gf4::BYTES;
                        Gf4::encode(&mut dst[off..off + Gf4::BYTES], val);
                    }
                }
            }
            3
        };

        for (cap_r, cap_c) in [(3, 4), (5, 6)] {
            ws.ple = None;
            ws.fill_mat = None;
            ws.ple_cap_rows = 0;
            ws.ple_cap_cols = 0;
            ws.ensure_ple_shape(cap_r, cap_c).unwrap();
            ws.active_cols_map.clear();
            ws.active_col_y.clear();
            for i in 0..4 {
                ws.active_cols_map.push(i);
                ws.active_col_y.push(0);
            }
            let parts = ws.solver_parts_mut(3, 4);
            let used_direct = 3 == parts.ple_cap_rows && 4 == parts.ple_cap_cols;
            if used_direct {
                parts.ple.redecompose(|view| {
                    let mut t = MatTarget::View(view);
                    let _ = fill_dep_prefix(
                        &mut t,
                        parts.active_map,
                        parts.active_col_y,
                        0,
                        parts.y_powers,
                        parts.row_y_weights,
                    );
                });
            } else {
                let mut t = MatTarget::Matrix(parts.fill_mat);
                let _ = fill_dep_prefix(
                    &mut t,
                    parts.active_map,
                    parts.active_col_y,
                    0,
                    parts.y_powers,
                    parts.row_y_weights,
                );
                parts.ple.redecompose_rect(parts.fill_mat, 3, 4);
            }
            let c_star = parts
                .ple
                .col_rank_profile()
                .iter()
                .enumerate()
                .take_while(|&(i, &p)| i == p)
                .count();
            assert_eq!(c_star, 1);
            assert!(c_star < parts.ple.rank());
            if used_direct {
                let mut t = MatTarget::Matrix(parts.fill_mat);
                let _ = fill_dep_prefix(
                    &mut t,
                    &parts.active_map[..2],
                    &parts.active_col_y[..2],
                    0,
                    parts.y_powers,
                    parts.row_y_weights,
                );
            }
            parts.ple.redecompose_rect(parts.fill_mat, 3, 2);
            parts
                .ple
                .right_kernel_column_into(0, &mut parts.kernel_vec[..2]);
            // In GF(4), e1 * x0 + e2 * 1 = 0 => x0 = e2, x1 = 1.
            assert_eq!(parts.kernel_vec[0], Elem::<Gf4>::from_index(2).unwrap());
            assert_eq!(parts.kernel_vec[1], Elem::<Gf4>::ONE);
        }

        // Exercise `v_limit = mult.min(max_y + 1)` skipping `v > max_y` and `actual_rows == 0` guard.
        let filt_y0 =
            PreparedFiltration::new_pinned(&geom, Bounds::new(0, 6), 2, false, limits, ff).unwrap();
        let recv = vec![Elem::<Gf4>::ZERO; geom.code_length()];
        let mut ws_y0 = WorkspaceCore::<Gf4>::empty_for_test();
        let res_y0 =
            filt_y0.solve_uniform_into(&recv[..2], None, 2, 6, Bounds::new(0, 6), &mut ws_y0);
        assert!(matches!(
            res_y0,
            Ok(_) | Err(Error::InsufficientInterpolationSpace { .. })
        ));
    }
}
