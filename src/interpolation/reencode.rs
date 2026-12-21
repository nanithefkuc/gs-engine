//! Uniform GS and factored KV re-encoding interpolation.
//!
//! Re-encoding maps coordinates onto a canonical or dominant `k`-subset `J`,
//! shifts `Y -> Y + e(X)` where `e` interpolates `J`, and solves the reduced
//! interpolation problem in quotient coordinates before reconstructing the
//! bivariate polynomial `Q'(X, Y) = Q(X, Y + e(X))`.

#![allow(dead_code)]

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::eval::{NewtonScratch, interpolate_newton_scratch};
use poly_ring::poly::{Polynomial, binomial};
use polymat::{PolynomialMatrix, ReductionWorkspace};

use crate::domain::{GeometryScratch, PreparedGeometry};
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, checked_triangular};
use crate::interpolation::MatrixView;
use crate::params::InterpolationBounds;

/// Precomputed domain factors for uniform Guruswami–Sudan re-encoding.
///
/// Fixes the canonical `k`-coordinate subset `J = points[0..dimension]`,
/// stores `psi(X) = prod_{i in J} (X - x_i)` and `g_rem(X) = G(X) / psi(X)`,
/// and precomputes all powers needed for basis generation and column
/// reconstruction.
#[derive(Clone, Debug)]
pub(crate) struct PreparedUniformReencode<F: FieldBuffer> {
    dimension: usize,
    multiplicity: usize,
    y_degree: usize,
    psi: Polynomial<F>,
    g_rem: Polynomial<F>,
    psi_powers: Vec<Polynomial<F>>,
    g_rem_powers: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> PreparedUniformReencode<F> {
    /// Prepare uniform re-encoding factors for `(dimension, multiplicity, y_degree)`.
    ///
    /// # Panics
    ///
    /// Panics if `dimension >= geometry.len()` or `multiplicity == 0`.
    pub(crate) fn new(
        geometry: &PreparedGeometry<F>,
        dimension: usize,
        multiplicity: usize,
        y_degree: usize,
    ) -> Result<Self, Error> {
        let points = geometry.points();
        assert!(
            dimension < points.len(),
            "PreparedUniformReencode::new: dimension {dimension} must be strictly less than code length {}",
            points.len()
        );
        assert!(
            multiplicity >= 1,
            "PreparedUniformReencode::new: multiplicity must be at least 1"
        );

        let mut psi = Polynomial::<F>::one()?;
        for &point in &points[..dimension] {
            psi = psi.multiply_x_plus(point.neg())?;
        }

        let mut g_rem = Polynomial::<F>::zero();
        let mut rem = Polynomial::<F>::zero();
        geometry
            .vanishing()
            .div_rem_into(&psi, &mut g_rem, &mut rem)?;
        assert!(
            rem.is_zero(),
            "PreparedUniformReencode::new: domain vanishing polynomial not divisible by canonical subset"
        );

        let max_psi_power = multiplicity.max(y_degree.saturating_sub(multiplicity));
        let psi_powers = build_power_table(&psi, max_psi_power, "uniform re-encoding psi powers")?;
        let g_rem_powers =
            build_power_table(&g_rem, multiplicity, "uniform re-encoding g_rem powers")?;

        Ok(Self {
            dimension,
            multiplicity,
            y_degree,
            psi,
            g_rem,
            psi_powers,
            g_rem_powers,
        })
    }

    #[must_use]
    pub(crate) const fn dimension(&self) -> usize {
        self.dimension
    }

    #[must_use]
    pub(crate) const fn multiplicity(&self) -> usize {
        self.multiplicity
    }

    #[must_use]
    pub(crate) const fn y_degree(&self) -> usize {
        self.y_degree
    }

    #[must_use]
    pub(crate) const fn psi(&self) -> &Polynomial<F> {
        &self.psi
    }

    #[must_use]
    pub(crate) const fn g_rem(&self) -> &Polynomial<F> {
        &self.g_rem
    }
}

/// Reusable workspace for uniform GS re-encoding interpolation.
#[derive(Debug)]
pub(crate) struct UniformReencodeScratch<F: FieldBuffer> {
    r: Polynomial<F>,
    e: Polynomial<F>,
    r_tilde: Polynomial<F>,
    neg_r_tilde: Polynomial<F>,
    neg_r_tilde_powers: Vec<Polynomial<F>>,
    mat: Option<PolynomialMatrix<F>>,
    reduction: ReductionWorkspace<F>,
    shifts: Vec<usize>,
    temp: Polynomial<F>,
    term: Polynomial<F>,
    rem: Polynomial<F>,
    pub(crate) erasure_vanishing: Polynomial<F>,
    pub(crate) erasure_r: Polynomial<F>,
    pub(crate) erasure_newton: NewtonScratch<F>,
    pub(crate) erasure_psi: Polynomial<F>,
    pub(crate) erasure_g_rem: Polynomial<F>,
    pub(crate) erasure_psi_powers: Vec<Polynomial<F>>,
    pub(crate) erasure_g_rem_powers: Vec<Polynomial<F>>,
    pub(crate) erasure_temp: Polynomial<F>,
    pub(crate) erasure_rem: Polynomial<F>,
}

impl<F: FieldBuffer> UniformReencodeScratch<F> {
    /// Construct an empty reusable uniform re-encoding workspace.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            r: Polynomial::zero(),
            e: Polynomial::zero(),
            r_tilde: Polynomial::zero(),
            neg_r_tilde: Polynomial::zero(),
            neg_r_tilde_powers: Vec::new(),
            mat: None,
            reduction: ReductionWorkspace::new(),
            shifts: Vec::new(),
            temp: Polynomial::zero(),
            term: Polynomial::zero(),
            rem: Polynomial::zero(),
            erasure_vanishing: Polynomial::zero(),
            erasure_r: Polynomial::zero(),
            erasure_newton: NewtonScratch::default(),
            erasure_psi: Polynomial::zero(),
            erasure_g_rem: Polynomial::zero(),
            erasure_psi_powers: Vec::new(),
            erasure_g_rem_powers: Vec::new(),
            erasure_temp: Polynomial::zero(),
            erasure_rem: Polynomial::zero(),
        }
    }
}

impl<F: FieldBuffer> Default for UniformReencodeScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Interpolate `Q'(X, Y) = Q(X, Y + e(X))` for uniform GS via `R = Psi * R_tilde + e`.
///
/// Writes the trailing-zero-stripped `Y`-coefficient rows of `Q'` into `output_rows`,
/// the degree-`< k` shift polynomial `e(X)` into `shift_out`, and returns the actual
/// `(1, y_weight)`-weighted degree of `Q'`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_uniform_reencode_into<F: FieldBuffer>(
    prepared: &PreparedUniformReencode<F>,
    geometry: &PreparedGeometry<F>,
    geom_scratch: &mut GeometryScratch<F>,
    received: &[Elem<F>],
    bounds: InterpolationBounds,
    scratch: &mut UniformReencodeScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
    shift_out: &mut Polynomial<F>,
) -> Result<usize, Error> {
    let code_len = geometry.len();
    assert_eq!(
        received.len(),
        code_len,
        "interpolate_uniform_reencode_into: received length {} does not match domain length {code_len}",
        received.len()
    );
    let dimension = prepared.dimension;
    let multiplicity = prepared.multiplicity;
    let y_weight = bounds.y_weight();
    assert_eq!(
        y_weight,
        dimension.saturating_sub(1),
        "interpolate_uniform_reencode_into: y_weight {y_weight} must equal k - 1 ({})",
        dimension.saturating_sub(1)
    );
    let y_degree = bounds.y_degree();
    assert!(
        y_degree <= prepared.y_degree,
        "interpolate_uniform_reencode_into: y_degree {y_degree} exceeds prepared y_degree {}",
        prepared.y_degree
    );
    let _ = checked_add(y_degree, 1, "uniform re-encoding module rows")?;

    geometry.interpolate_into(received, geom_scratch, &mut scratch.r)?;
    scratch
        .r
        .div_rem_into(&prepared.psi, &mut scratch.r_tilde, &mut scratch.e)?;

    interpolate_uniform_reencode_core(
        code_len,
        dimension,
        multiplicity,
        &prepared.psi_powers,
        &prepared.g_rem_powers,
        bounds,
        scratch,
        output_rows,
        shift_out,
    )
}

/// Uniform GS re-encoding over active-erasure factors stored in `scratch`
/// (used by erasure-punctured GS without widening `gs::Workspace` auto-trait bounds).
#[allow(clippy::too_many_arguments)]
pub(crate) fn interpolate_uniform_reencode_active_into<F: FieldBuffer>(
    code_len: usize,
    dimension: usize,
    multiplicity: usize,
    max_psi_power: usize,
    bounds: InterpolationBounds,
    scratch: &mut UniformReencodeScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
    shift_out: &mut Polynomial<F>,
) -> Result<usize, Error> {
    scratch
        .erasure_r
        .div_rem_into(&scratch.erasure_psi, &mut scratch.r_tilde, &mut scratch.e)?;
    let psi_powers = core::mem::take(&mut scratch.erasure_psi_powers);
    let g_rem_powers = core::mem::take(&mut scratch.erasure_g_rem_powers);
    let res = interpolate_uniform_reencode_core(
        code_len,
        dimension,
        multiplicity,
        &psi_powers[..=max_psi_power],
        &g_rem_powers[..=multiplicity],
        bounds,
        scratch,
        output_rows,
        shift_out,
    );
    scratch.erasure_psi_powers = psi_powers;
    scratch.erasure_g_rem_powers = g_rem_powers;
    res
}

#[allow(clippy::too_many_arguments)]
fn interpolate_uniform_reencode_core<F: FieldBuffer>(
    code_len: usize,
    dimension: usize,
    multiplicity: usize,
    psi_powers: &[Polynomial<F>],
    g_rem_powers: &[Polynomial<F>],
    bounds: InterpolationBounds,
    scratch: &mut UniformReencodeScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
    shift_out: &mut Polynomial<F>,
) -> Result<usize, Error> {
    let y_weight = bounds.y_weight();
    assert_eq!(
        y_weight,
        dimension.saturating_sub(1),
        "interpolate_uniform_reencode_into: y_weight {y_weight} must equal k - 1 ({})",
        dimension.saturating_sub(1)
    );
    let y_degree = bounds.y_degree();
    let rows = checked_add(y_degree, 1, "uniform re-encoding module rows")?;

    populate_uniform_matrix(
        psi_powers,
        g_rem_powers,
        scratch,
        rows,
        multiplicity,
        y_degree,
    )?;

    let mat = scratch.mat.as_mut().expect("matrix initialized");
    mat.reduce_weak_popov_scratch(&scratch.shifts, &mut scratch.reduction)
        .map_err(|err| Error::from_matrix_error(&err, F::BYTES, size_of::<Polynomial<F>>()))?;

    let (best_row, best_shifted_deg) = select_minimal_shifted_row(mat, &scratch.shifts, rows)?;
    let offset = (multiplicity as u128) * (dimension as u128);
    let total = (best_shifted_deg as u128) + offset;
    debug_assert!(total >= y_degree as u128);
    let actual_deg_u128 = total - (y_degree as u128);
    if actual_deg_u128 > bounds.weighted_degree() as u128 {
        let constraints = checked_mul(
            code_len,
            checked_triangular(multiplicity, "uniform interpolation constraints")?,
            "uniform interpolation constraints",
        )?;
        return Err(Error::InsufficientInterpolationSpace {
            monomials: bounds.monomials(),
            constraints,
        });
    }
    let actual_deg = usize::try_from(actual_deg_u128).map_err(|_| Error::GeometryOverflow {
        resource: "uniform re-encoding weighted degree",
    })?;

    reconstruct_uniform_rows(
        psi_powers,
        scratch,
        best_row,
        rows,
        multiplicity,
        output_rows,
    )?;
    shift_out.assign_packed(scratch.e.as_packed())?;
    debug_assert_eq!(actual_weighted_degree(output_rows, y_weight)?, actual_deg);
    Ok(actual_deg)
}

fn populate_uniform_matrix<F: FieldBuffer>(
    psi_powers: &[Polynomial<F>],
    g_rem_powers: &[Polynomial<F>],
    scratch: &mut UniformReencodeScratch<F>,
    rows: usize,
    multiplicity: usize,
    y_degree: usize,
) -> Result<(), Error> {
    scratch
        .neg_r_tilde
        .assign_packed(scratch.r_tilde.as_packed())?;
    scratch.neg_r_tilde.negate_assign();

    ensure_poly_vec_len(
        &mut scratch.neg_r_tilde_powers,
        multiplicity + 1,
        "uniform re-encoding (-R_tilde) powers",
    )?;
    scratch.neg_r_tilde_powers[0].set_zero();
    scratch.neg_r_tilde_powers[0].set_coefficient(0, Elem::<F>::ONE)?;
    if multiplicity >= 1 {
        scratch.neg_r_tilde_powers[1].assign_packed(scratch.neg_r_tilde.as_packed())?;
    }
    for power in 2..=multiplicity {
        let (head, tail) = scratch.neg_r_tilde_powers.split_at_mut(power);
        if power.is_multiple_of(2) {
            head[power / 2].square_into(&mut tail[0])?;
        } else {
            head[power - 1].multiply_into(&scratch.neg_r_tilde, &mut tail[0])?;
        }
    }

    let needs_new_mat = scratch
        .mat
        .as_ref()
        .is_none_or(|mat| mat.shape() != (rows, rows));
    if needs_new_mat {
        scratch.mat =
            Some(PolynomialMatrix::zeros(rows, rows).map_err(|err| {
                Error::from_matrix_error(&err, F::BYTES, size_of::<Polynomial<F>>())
            })?);
    } else if let Some(mat) = scratch.mat.as_mut() {
        mat.clear_entries();
    }
    let mat = scratch.mat.as_mut().expect("matrix initialized");

    for row_idx in 0..multiplicity.min(rows) {
        let g_pow = &g_rem_powers[multiplicity - row_idx];
        for col_idx in 0..row_idx {
            let neg_r_pow = &scratch.neg_r_tilde_powers[row_idx - col_idx];
            if neg_r_pow.is_zero() {
                continue;
            }
            let binom = binomial::<F>(row_idx, col_idx);
            if binom.is_zero() {
                continue;
            }
            g_pow.multiply_into(neg_r_pow, &mut scratch.term)?;
            scratch.term.scale_assign(binom);
            mat.assign_entry(row_idx, col_idx, &scratch.term)
                .map_err(|err| {
                    Error::from_matrix_error(&err, F::BYTES, size_of::<Polynomial<F>>())
                })?;
        }
        mat.assign_entry(row_idx, row_idx, g_pow)
            .map_err(|err| Error::from_matrix_error(&err, F::BYTES, size_of::<Polynomial<F>>()))?;
    }

    for row_idx in multiplicity..rows {
        let psi_pow = &psi_powers[row_idx - multiplicity];
        for sub_col in 0..multiplicity {
            let neg_r_pow = &scratch.neg_r_tilde_powers[multiplicity - sub_col];
            if neg_r_pow.is_zero() {
                continue;
            }
            let binom = binomial::<F>(multiplicity, sub_col);
            if binom.is_zero() {
                continue;
            }
            let col_idx = (row_idx - multiplicity) + sub_col;
            psi_pow.multiply_into(neg_r_pow, &mut scratch.term)?;
            scratch.term.scale_assign(binom);
            mat.assign_entry(row_idx, col_idx, &scratch.term)
                .map_err(|err| {
                    Error::from_matrix_error(&err, F::BYTES, size_of::<Polynomial<F>>())
                })?;
        }
        mat.assign_entry(row_idx, row_idx, psi_pow)
            .map_err(|err| Error::from_matrix_error(&err, F::BYTES, size_of::<Polynomial<F>>()))?;
    }

    reserve_vec_capacity(&mut scratch.shifts, rows, "uniform re-encoding shifts")?;
    scratch.shifts.clear();
    for col_idx in 0..rows {
        scratch.shifts.push(y_degree - col_idx);
    }
    Ok(())
}

fn select_minimal_shifted_row<F: FieldBuffer>(
    mat: &PolynomialMatrix<F>,
    shifts: &[usize],
    rows: usize,
) -> Result<(usize, usize), Error> {
    let mut best: Option<(usize, usize, usize)> = None;
    for row_idx in 0..rows {
        let mut row_lead: Option<(usize, usize)> = None;
        for (col_idx, &shift) in shifts.iter().enumerate() {
            let Some(deg) = mat.entry(row_idx, col_idx).and_then(Polynomial::degree) else {
                continue;
            };
            let shifted = checked_add(deg, shift, "uniform re-encoding shifted degree")?;
            if row_lead.is_none_or(|(best_deg, best_col)| (shifted, col_idx) > (best_deg, best_col))
            {
                row_lead = Some((shifted, col_idx));
            }
        }
        if let Some((shifted_deg, lead_col)) = row_lead
            && best.is_none_or(|(_, best_deg, best_col)| {
                (shifted_deg, lead_col) < (best_deg, best_col)
            })
        {
            best = Some((row_idx, shifted_deg, lead_col));
        }
    }
    let (best_row, best_shifted_deg, _) = best.expect("reduced uniform module has a nonzero row");
    Ok((best_row, best_shifted_deg))
}

fn reconstruct_uniform_rows<F: FieldBuffer>(
    psi_powers: &[Polynomial<F>],
    scratch: &mut UniformReencodeScratch<F>,
    best_row: usize,
    rows: usize,
    multiplicity: usize,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<(), Error> {
    let mat = scratch.mat.as_ref().expect("matrix initialized");
    ensure_poly_vec_len(output_rows, rows, "uniform re-encoding output rows")?;
    output_rows.truncate(rows);
    for (col_idx, out_row) in output_rows.iter_mut().enumerate() {
        let entry = mat
            .entry(best_row, col_idx)
            .expect("valid matrix row and column");
        if entry.is_zero() {
            out_row.set_zero();
        } else if col_idx <= multiplicity {
            entry.multiply_into(&psi_powers[multiplicity - col_idx], out_row)?;
        } else {
            entry.div_rem_into(
                &psi_powers[col_idx - multiplicity],
                out_row,
                &mut scratch.rem,
            )?;
            debug_assert!(
                scratch.rem.is_zero(),
                "uniform re-encoding quotient column must divide exactly by Psi^(a - s)"
            );
        }
    }
    strip_trailing_zero_rows(output_rows);
    Ok(())
}

/// Reusable workspace for factored Kötter–Vardy re-encoding interpolation.
#[derive(Debug)]
pub(crate) struct KvReencodeScratch<F: FieldBuffer> {
    select_indices: Vec<usize>,
    select_scores: Vec<usize>,
    dom_symbols: Vec<Elem<F>>,
    is_in_j: Vec<bool>,
    j_points: Vec<Elem<F>>,
    j_values: Vec<Elem<F>>,
    j_mults: Vec<usize>,
    newton: NewtonScratch<F>,
    e: Polynomial<F>,
    e_vals: Vec<Elem<F>>,
    psi_polys: Vec<Polynomial<F>>,
    a_polys: Vec<Polynomial<F>>,
    row_shifted_deg: Vec<usize>,
    psi_jets: Vec<Elem<F>>,
    z_pows: Vec<Elem<F>>,
    q_jets: Vec<Elem<F>>,
    a_jet: Vec<Elem<F>>,
    prod: Vec<Elem<F>>,
    temp: Polynomial<F>,
}

impl<F: FieldBuffer> KvReencodeScratch<F> {
    /// Construct an empty reusable factored KV re-encoding workspace.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            select_indices: Vec::new(),
            select_scores: Vec::new(),
            dom_symbols: Vec::new(),
            is_in_j: Vec::new(),
            j_points: Vec::new(),
            j_values: Vec::new(),
            j_mults: Vec::new(),
            newton: NewtonScratch::default(),
            e: Polynomial::zero(),
            e_vals: Vec::new(),
            psi_polys: Vec::new(),
            a_polys: Vec::new(),
            row_shifted_deg: Vec::new(),
            psi_jets: Vec::new(),
            z_pows: Vec::new(),
            q_jets: Vec::new(),
            a_jet: Vec::new(),
            prod: Vec::new(),
            temp: Polynomial::zero(),
        }
    }
}

impl<F: FieldBuffer> Default for KvReencodeScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

/// Interpolate `Q'(X, Y) = Q(X, Y + e(X))` for general KV multiplicity matrices via
/// factored quotient coordinates `Q'_b = Psi_b * A_b`.
///
/// Returns `Ok(None)` if fewer than `dimension` coordinates have positive multiplicity.
/// Otherwise writes the trailing-zero-stripped `Y`-coefficient rows of `Q'` into
/// `output_rows`, writes `e(X)` (`deg < dimension`) into `shift_out`, and returns
/// `Ok(Some(actual_weighted_degree))`.
///
/// # Panics
///
/// Panics if `matrix.rows() != points.len()`, `dimension == 0`, `dimension > points.len()`,
/// or `bounds.y_weight() != dimension - 1`.
pub(crate) fn interpolate_kv_reencode_into<F: FieldBuffer>(
    points: &[Elem<F>],
    matrix: MatrixView<'_, F>,
    dimension: usize,
    bounds: InterpolationBounds,
    scratch: &mut KvReencodeScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
    shift_out: &mut Polynomial<F>,
) -> Result<Option<usize>, Error> {
    let code_len = points.len();
    assert_eq!(
        matrix.rows(),
        code_len,
        "interpolate_kv_reencode_into: matrix rows {} does not match points length {code_len}",
        matrix.rows()
    );
    assert!(
        dimension > 0 && dimension <= code_len,
        "interpolate_kv_reencode_into: invalid dimension {dimension} for length {code_len}"
    );
    let y_weight = bounds.y_weight();
    assert_eq!(
        y_weight,
        dimension - 1,
        "interpolate_kv_reencode_into: y_weight {y_weight} must equal dimension - 1 ({})",
        dimension - 1
    );

    if !select_dominant_subset(points, matrix, dimension, scratch)? {
        return Ok(None);
    }

    interpolate_newton_scratch(
        &mut scratch.e,
        &scratch.j_points,
        &scratch.j_values,
        &mut scratch.newton,
    )?;

    reserve_vec_capacity(
        &mut scratch.e_vals,
        code_len,
        "KV re-encoding e evaluations",
    )?;
    scratch.e_vals.clear();
    for (coord, &point) in points.iter().enumerate() {
        if scratch.is_in_j[coord] {
            let expected = scratch.dom_symbols[coord];
            debug_assert_eq!(scratch.e.evaluate(point), expected);
            scratch.e_vals.push(expected);
        } else {
            scratch.e_vals.push(scratch.e.evaluate(point));
        }
    }

    let y_degree = bounds.y_degree();
    let rows = checked_add(y_degree, 1, "KV re-encoding Y rows")?;
    build_factored_psi_basis(scratch, y_degree, rows, y_weight)?;

    ensure_vec_len(
        &mut scratch.z_pows,
        rows,
        Elem::<F>::ZERO,
        "KV re-encoding Z powers",
    )?;

    for (coord, &point) in points.iter().enumerate() {
        let row = matrix.row(coord).expect("coord < matrix.rows()");
        if row.is_empty() {
            continue;
        }
        let in_j = scratch.is_in_j[coord];
        let dom_sym = scratch.dom_symbols[coord];
        let shift_val = scratch.e_vals[coord];

        let mut max_res_mult = 0usize;
        for entry in row {
            if !(in_j && entry.symbol == dom_sym) {
                max_res_mult = max_res_mult.max(entry.multiplicity);
            }
        }
        if max_res_mult == 0 {
            continue;
        }

        let psi_jet_len = checked_mul(rows, max_res_mult, "KV re-encoding Psi jets")?;
        ensure_vec_len(
            &mut scratch.psi_jets,
            psi_jet_len,
            Elem::<F>::ZERO,
            "KV re-encoding Psi jets",
        )?;
        for col in 0..rows {
            eval_hasse_jet_into(
                &scratch.psi_polys[col],
                point,
                &mut scratch.psi_jets[col * max_res_mult..(col + 1) * max_res_mult],
            );
        }

        for entry in row {
            if in_j && entry.symbol == dom_sym {
                continue;
            }
            let shifted_y = entry.symbol.sub(shift_val);
            apply_factored_kotter_point(
                scratch,
                rows,
                point,
                shifted_y,
                entry.multiplicity,
                max_res_mult,
            )?;
        }
    }

    let best_deg = reconstruct_kv_rows(matrix, bounds, scratch, rows, y_weight, output_rows)?;
    shift_out.assign_packed(scratch.e.as_packed())?;
    Ok(Some(best_deg))
}

fn select_dominant_subset<F: FieldBuffer>(
    points: &[Elem<F>],
    matrix: MatrixView<'_, F>,
    dimension: usize,
    scratch: &mut KvReencodeScratch<F>,
) -> Result<bool, Error> {
    let code_len = points.len();
    ensure_vec_len(
        &mut scratch.select_scores,
        code_len,
        0,
        "KV re-encoding scores",
    )?;
    ensure_vec_len(
        &mut scratch.dom_symbols,
        code_len,
        Elem::<F>::ZERO,
        "KV re-encoding dominant symbols",
    )?;
    ensure_vec_len(
        &mut scratch.is_in_j,
        code_len,
        false,
        "KV re-encoding subset mask",
    )?;
    reserve_vec_capacity(
        &mut scratch.select_indices,
        code_len,
        "KV re-encoding indices",
    )?;

    scratch.select_indices.clear();
    scratch.is_in_j[..code_len].fill(false);

    for coord in 0..code_len {
        let row = matrix.row(coord).expect("coord < matrix.rows()");
        if row.is_empty() {
            continue;
        }
        let mut max_mult = 0usize;
        let mut dom_sym = Elem::<F>::ZERO;
        for entry in row {
            if entry.multiplicity > max_mult {
                max_mult = entry.multiplicity;
                dom_sym = entry.symbol;
            }
        }
        scratch.select_scores[coord] = max_mult;
        scratch.dom_symbols[coord] = dom_sym;
        scratch.select_indices.push(coord);
    }

    if scratch.select_indices.len() < dimension {
        return Ok(false);
    }

    {
        let scores = &scratch.select_scores;
        scratch.select_indices.sort_unstable_by(|&lhs, &rhs| {
            scores[rhs].cmp(&scores[lhs]).then_with(|| lhs.cmp(&rhs))
        });
    }
    scratch.select_indices[..dimension].sort_unstable();

    reserve_vec_capacity(&mut scratch.j_points, dimension, "KV re-encoding J points")?;
    reserve_vec_capacity(&mut scratch.j_values, dimension, "KV re-encoding J values")?;
    reserve_vec_capacity(
        &mut scratch.j_mults,
        dimension,
        "KV re-encoding J multiplicities",
    )?;
    scratch.j_points.clear();
    scratch.j_values.clear();
    scratch.j_mults.clear();

    for &coord in &scratch.select_indices[..dimension] {
        scratch.is_in_j[coord] = true;
        scratch.j_points.push(points[coord]);
        scratch.j_values.push(scratch.dom_symbols[coord]);
        scratch.j_mults.push(scratch.select_scores[coord]);
    }
    Ok(true)
}

fn build_factored_psi_basis<F: FieldBuffer>(
    scratch: &mut KvReencodeScratch<F>,
    y_degree: usize,
    rows: usize,
    y_weight: usize,
) -> Result<(), Error> {
    ensure_poly_vec_len(&mut scratch.psi_polys, rows, "KV re-encoding Psi factors")?;

    // Build Psi_b(X) = prod_{i in J} (X - x_i)^{(m_i - b)_+} backwards from b = y_degree down to 0.
    scratch.psi_polys[y_degree].set_zero();
    scratch.psi_polys[y_degree].set_coefficient(0, Elem::<F>::ONE)?;
    for (&point, &mult) in scratch.j_points.iter().zip(&scratch.j_mults) {
        for _ in y_degree..mult {
            multiply_x_minus_in_place(&mut scratch.psi_polys[y_degree], point, &mut scratch.temp)?;
        }
    }
    for col in (0..y_degree).rev() {
        {
            let (head, tail) = scratch.psi_polys.split_at_mut(col + 1);
            head[col].assign_packed(tail[0].as_packed())?;
        }
        for (&point, &mult) in scratch.j_points.iter().zip(&scratch.j_mults) {
            if mult > col {
                multiply_x_minus_in_place(&mut scratch.psi_polys[col], point, &mut scratch.temp)?;
            }
        }
    }

    reserve_vec_capacity(
        &mut scratch.row_shifted_deg,
        rows,
        "KV re-encoding row degrees",
    )?;
    scratch.row_shifted_deg.clear();
    for col in 0..rows {
        let psi_deg = scratch.psi_polys[col]
            .degree()
            .expect("Psi_b factor is monic and nonzero");
        let sigma = checked_add(
            checked_mul(y_weight, col, "KV re-encoding column shift")?,
            psi_deg,
            "KV re-encoding column shift",
        )?;
        scratch.row_shifted_deg.push(sigma);
    }

    let matrix_entries = checked_mul(rows, rows, "KV re-encoding quotient matrix")?;
    ensure_poly_vec_len(
        &mut scratch.a_polys,
        matrix_entries,
        "KV re-encoding quotient matrix",
    )?;
    for row_idx in 0..rows {
        for col_idx in 0..rows {
            let entry = &mut scratch.a_polys[row_idx * rows + col_idx];
            entry.set_zero();
            if row_idx == col_idx {
                entry.set_coefficient(0, Elem::<F>::ONE)?;
            }
        }
    }
    Ok(())
}

fn init_point_q_jets<F: FieldBuffer>(
    scratch: &mut KvReencodeScratch<F>,
    rows: usize,
    point: Elem<F>,
    shifted_y: Elem<F>,
    multiplicity: usize,
    max_res_mult: usize,
) -> Result<(usize, usize), Error> {
    let y_order_count = rows.min(multiplicity);
    scratch.z_pows[0] = Elem::<F>::ONE;
    for power in 1..rows {
        scratch.z_pows[power] = scratch.z_pows[power - 1].mul(shifted_y);
    }

    let row_jet_stride = checked_mul(y_order_count, multiplicity, "KV re-encoding Q jet stride")?;
    let total_q_jets = checked_mul(rows, row_jet_stride, "KV re-encoding Q jets")?;
    ensure_vec_len(
        &mut scratch.q_jets,
        total_q_jets,
        Elem::<F>::ZERO,
        "KV re-encoding Q jets",
    )?;
    scratch.q_jets[..total_q_jets].fill(Elem::<F>::ZERO);

    ensure_vec_len(
        &mut scratch.a_jet,
        multiplicity,
        Elem::<F>::ZERO,
        "KV re-encoding A jet",
    )?;
    ensure_vec_len(
        &mut scratch.prod,
        multiplicity,
        Elem::<F>::ZERO,
        "KV re-encoding product jet",
    )?;

    for row_idx in 0..rows {
        for col_idx in 0..rows {
            let a_entry = &scratch.a_polys[row_idx * rows + col_idx];
            if a_entry.is_zero() {
                continue;
            }
            eval_hasse_jet_into(a_entry, point, &mut scratch.a_jet[..multiplicity]);

            let psi_col =
                &scratch.psi_jets[col_idx * max_res_mult..col_idx * max_res_mult + multiplicity];
            for x_order in 0..multiplicity {
                let mut acc = Elem::<F>::ZERO;
                for split in 0..=x_order {
                    let psi_term = psi_col[split];
                    let a_term = scratch.a_jet[x_order - split];
                    if !psi_term.is_zero() && !a_term.is_zero() {
                        acc = acc.add(psi_term.mul(a_term));
                    }
                }
                scratch.prod[x_order] = acc;
            }

            let y_limit = col_idx.min(y_order_count - 1);
            for y_order in 0..=y_limit {
                let z_pow = scratch.z_pows[col_idx - y_order];
                if z_pow.is_zero() {
                    continue;
                }
                let binom = binomial::<F>(col_idx, y_order);
                if binom.is_zero() {
                    continue;
                }
                let factor = binom.mul(z_pow);
                let q_start = (row_idx * y_order_count + y_order) * multiplicity;
                let x_limit = multiplicity - y_order;
                let q_slice = &mut scratch.q_jets[q_start..q_start + x_limit];
                for (q_slot, &prod_val) in q_slice.iter_mut().zip(&scratch.prod[..x_limit]) {
                    if !prod_val.is_zero() {
                        *q_slot = q_slot.add(factor.mul(prod_val));
                    }
                }
            }
        }
    }
    Ok((y_order_count, row_jet_stride))
}

fn apply_factored_kotter_point<F: FieldBuffer>(
    scratch: &mut KvReencodeScratch<F>,
    rows: usize,
    point: Elem<F>,
    shifted_y: Elem<F>,
    multiplicity: usize,
    max_res_mult: usize,
) -> Result<(), Error> {
    let (y_order_count, row_jet_stride) =
        init_point_q_jets(scratch, rows, point, shifted_y, multiplicity, max_res_mult)?;

    for total_order in 0..multiplicity {
        for x_order in 0..=total_order {
            let y_order = total_order - x_order;
            if y_order >= y_order_count {
                continue;
            }

            let mut pivot: Option<usize> = None;
            for row_idx in 0..rows {
                let disc =
                    scratch.q_jets[(row_idx * y_order_count + y_order) * multiplicity + x_order];
                if disc.is_zero() {
                    continue;
                }
                if pivot.is_none_or(|best| {
                    (scratch.row_shifted_deg[row_idx], row_idx)
                        < (scratch.row_shifted_deg[best], best)
                }) {
                    pivot = Some(row_idx);
                }
            }
            let Some(pivot_row) = pivot else {
                continue;
            };

            let delta_p_inv = scratch.q_jets
                [(pivot_row * y_order_count + y_order) * multiplicity + x_order]
                .inv();

            for row_idx in 0..rows {
                if row_idx == pivot_row {
                    continue;
                }
                let delta_j =
                    scratch.q_jets[(row_idx * y_order_count + y_order) * multiplicity + x_order];
                if delta_j.is_zero() {
                    continue;
                }
                let neg_ratio = delta_j.mul(delta_p_inv).neg();

                let (dst_a, src_a) =
                    disjoint_slice_pair_mut(&mut scratch.a_polys, rows, row_idx, pivot_row);
                for (a_dst, a_src) in dst_a.iter_mut().zip(src_a.iter()) {
                    if !a_src.is_zero() {
                        a_dst.add_scaled_assign(neg_ratio, a_src)?;
                    }
                }

                let (dst_q, src_q) = disjoint_slice_pair_mut(
                    &mut scratch.q_jets,
                    row_jet_stride,
                    row_idx,
                    pivot_row,
                );
                for vp in 0..y_order_count {
                    let u_start = total_order.saturating_sub(vp);
                    let u_end = multiplicity - vp;
                    let base = vp * multiplicity;
                    let dst = &mut dst_q[base + u_start..base + u_end];
                    let src = &src_q[base + u_start..base + u_end];
                    for (dst_slot, &src_val) in dst.iter_mut().zip(src) {
                        if !src_val.is_zero() {
                            *dst_slot = dst_slot.add(neg_ratio.mul(src_val));
                        }
                    }
                }
            }

            let pivot_start = pivot_row * rows;
            for col_idx in 0..rows {
                multiply_x_minus_in_place(
                    &mut scratch.a_polys[pivot_start + col_idx],
                    point,
                    &mut scratch.temp,
                )?;
            }

            let q_pivot =
                &mut scratch.q_jets[pivot_row * row_jet_stride..(pivot_row + 1) * row_jet_stride];
            for vp in 0..y_order_count {
                let u_end = multiplicity - vp;
                let slice = &mut q_pivot[vp * multiplicity..vp * multiplicity + u_end];
                for up in (1..u_end).rev() {
                    slice[up] = slice[up - 1];
                }
                slice[0] = Elem::<F>::ZERO;
            }
            scratch.row_shifted_deg[pivot_row] = checked_add(
                scratch.row_shifted_deg[pivot_row],
                1,
                "KV re-encoding shifted degree",
            )?;
        }
    }
    Ok(())
}

fn reconstruct_kv_rows<F: FieldBuffer>(
    matrix: MatrixView<'_, F>,
    bounds: InterpolationBounds,
    scratch: &mut KvReencodeScratch<F>,
    rows: usize,
    y_weight: usize,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    let mut best_row = 0usize;
    let mut best_deg = scratch.row_shifted_deg[0];
    for (row_idx, &row_deg) in scratch
        .row_shifted_deg
        .iter()
        .enumerate()
        .take(rows)
        .skip(1)
    {
        if (row_deg, row_idx) < (best_deg, best_row) {
            best_row = row_idx;
            best_deg = row_deg;
        }
    }

    if best_deg > bounds.weighted_degree() {
        return Err(Error::InsufficientInterpolationSpace {
            monomials: bounds.monomials(),
            constraints: matrix.cost(),
        });
    }

    ensure_poly_vec_len(output_rows, rows, "KV re-encoding output rows")?;
    output_rows.truncate(rows);
    let best_start = best_row * rows;
    for (col_idx, out_row) in output_rows.iter_mut().enumerate() {
        let a_entry = &scratch.a_polys[best_start + col_idx];
        if a_entry.is_zero() {
            out_row.set_zero();
        } else {
            scratch.psi_polys[col_idx].multiply_into(a_entry, out_row)?;
        }
    }
    strip_trailing_zero_rows(output_rows);
    debug_assert_eq!(actual_weighted_degree(output_rows, y_weight)?, best_deg);
    Ok(best_deg)
}

fn build_power_table<F: FieldBuffer>(
    base: &Polynomial<F>,
    max_power: usize,
    resource: &'static str,
) -> Result<Vec<Polynomial<F>>, Error> {
    let count = checked_add(max_power, 1, resource)?;
    let bytes = checked_mul(count, size_of::<Polynomial<F>>(), resource)?;
    let mut powers = Vec::new();
    powers
        .try_reserve_exact(count)
        .map_err(|_| Error::ReserveFailed { bytes })?;
    powers.push(Polynomial::one()?);
    for power in 1..=max_power {
        let next = if power == 1 {
            base.clone()
        } else {
            powers[power - 1].multiply(base)?
        };
        powers.push(next);
    }
    Ok(powers)
}

fn reserve_vec_capacity<T>(
    buf: &mut Vec<T>,
    required: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.capacity() < required {
        let extra = required - buf.len();
        let bytes = checked_mul(required, size_of::<T>(), resource)?;
        buf.try_reserve_exact(extra)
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
        let extra = required - buf.len();
        let bytes = checked_mul(required, size_of::<T>(), resource)?;
        buf.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
        buf.resize(required, fill);
    }
    Ok(())
}

fn ensure_poly_vec_len<F: FieldBuffer>(
    buf: &mut Vec<Polynomial<F>>,
    required: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.len() < required {
        let extra = required - buf.len();
        let bytes = checked_mul(required, size_of::<Polynomial<F>>(), resource)?;
        buf.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
        buf.resize_with(required, Polynomial::zero);
    }
    Ok(())
}

fn disjoint_slice_pair_mut<T>(
    buf: &mut [T],
    stride: usize,
    first: usize,
    second: usize,
) -> (&mut [T], &[T]) {
    debug_assert_ne!(first, second);
    if first < second {
        let (head, tail) = buf.split_at_mut(second * stride);
        (
            &mut head[first * stride..(first + 1) * stride],
            &tail[..stride],
        )
    } else {
        let (head, tail) = buf.split_at_mut(first * stride);
        (
            &mut tail[..stride],
            &head[second * stride..(second + 1) * stride],
        )
    }
}

pub(crate) fn build_power_table_into<F: FieldBuffer>(
    base: &Polynomial<F>,
    max_power: usize,
    powers: &mut Vec<Polynomial<F>>,
    resource: &'static str,
) -> Result<(), Error> {
    let count = checked_add(max_power, 1, resource)?;
    ensure_poly_vec_len(powers, count, resource)?;
    powers[0].set_zero();
    powers[0].set_coefficient(0, Elem::<F>::ONE)?;
    if max_power >= 1 {
        powers[1].assign_packed(base.as_packed())?;
    }
    for power in 2..=max_power {
        let (head, tail) = powers.split_at_mut(power);
        if power.is_multiple_of(2) {
            head[power / 2].square_into(&mut tail[0])?;
        } else {
            head[power - 1].multiply_into(&head[1], &mut tail[0])?;
        }
    }
    Ok(())
}

pub(crate) fn multiply_x_minus_in_place<F: FieldBuffer>(
    poly: &mut Polynomial<F>,
    x: Elem<F>,
    temp: &mut Polynomial<F>,
) -> Result<(), Error> {
    if poly.is_zero() {
        return Ok(());
    }
    temp.set_zero();
    temp.add_scaled_shifted_assign(Elem::<F>::ONE, poly, 1)?;
    temp.add_scaled_assign(x.neg(), poly)?;
    core::mem::swap(poly, temp);
    Ok(())
}

fn eval_hasse_jet_into<F: FieldBuffer>(poly: &Polynomial<F>, point: Elem<F>, out: &mut [Elem<F>]) {
    out.fill(Elem::<F>::ZERO);
    let m = out.len();
    if m == 0 || poly.is_zero() {
        return;
    }
    let mut active = 1usize;
    for coeff in poly.coefficients().rev() {
        for k in (1..active).rev() {
            out[k] = out[k].mul(point).add(out[k - 1]);
        }
        out[0] = out[0].mul(point).add(coeff);
        if active < m {
            active += 1;
        }
    }
}

fn strip_trailing_zero_rows<F: FieldBuffer>(rows: &mut Vec<Polynomial<F>>) {
    while rows.last().is_some_and(Polynomial::is_zero) {
        rows.pop();
    }
}

fn actual_weighted_degree<F: FieldBuffer>(
    rows: &[Polynomial<F>],
    y_weight: usize,
) -> Result<usize, Error> {
    let mut max_deg = 0usize;
    for (y_deg, row) in rows.iter().enumerate() {
        if let Some(x_deg) = row.degree() {
            let weighted_y = checked_mul(y_deg, y_weight, "bivariate weighted degree")?;
            let term_deg = checked_add(weighted_y, x_deg, "bivariate weighted degree")?;
            max_deg = max_deg.max(term_deg);
        }
    }
    Ok(max_deg)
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
    use poly_ring::poly::{Polynomial, binomial};
    use poly_ring::roots::{RothRuckensteinLimits, roth_ruckenstein_roots};

    use super::*;
    use crate::interpolation::Multiplicity;

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn gf8(raw: u8) -> Elem<Gf8> {
        Elem::<Gf8>::from_raw(raw)
    }

    fn m31(raw: u32) -> Elem<Mersenne31> {
        Elem::<Mersenne31>::from_raw(raw)
    }

    fn goldi(raw: u64) -> Elem<Goldilocks> {
        Elem::<Goldilocks>::from_raw(raw)
    }

    fn hasse_eval_bivariate<F: FieldBuffer>(
        rows: &[Polynomial<F>],
        x: Elem<F>,
        y: Elem<F>,
        x_order: usize,
        y_order: usize,
    ) -> Elem<F> {
        let mut total = Elem::<F>::ZERO;
        for (b, row) in rows.iter().enumerate() {
            if b < y_order || row.is_zero() {
                continue;
            }
            let y_factor = binomial::<F>(b, y_order).mul(y.pow((b - y_order) as u128));
            if y_factor.is_zero() {
                continue;
            }
            let mut x_sum = Elem::<F>::ZERO;
            for (d, coeff) in row.coefficients().enumerate() {
                if d < x_order || coeff.is_zero() {
                    continue;
                }
                let x_factor = binomial::<F>(d, x_order).mul(x.pow((d - x_order) as u128));
                x_sum = x_sum.add(coeff.mul(x_factor));
            }
            total = total.add(x_sum.mul(y_factor));
        }
        total
    }

    fn assert_vanishes_with_multiplicity<F: FieldBuffer>(
        rows: &[Polynomial<F>],
        x: Elem<F>,
        y: Elem<F>,
        multiplicity: usize,
    ) {
        assert!(!rows.is_empty(), "interpolated polynomial must be nonzero");
        for u in 0..multiplicity {
            for v in 0..(multiplicity - u) {
                let val = hasse_eval_bivariate(rows, x, y, u, v);
                assert!(
                    val.is_zero(),
                    "Hasse derivative ({u}, {v}) nonzero at ({x:?}, {y:?}): {val:?}"
                );
            }
        }
    }

    fn unshift_bivariate<F: FieldBuffer>(
        shifted_rows: &[Polynomial<F>],
        e: &Polynomial<F>,
    ) -> Vec<Polynomial<F>> {
        let l = shifted_rows.len().saturating_sub(1);
        let neg_e = e.negated();
        let mut neg_e_pows = Vec::with_capacity(l + 1);
        neg_e_pows.push(Polynomial::<F>::one().unwrap());
        for p in 1..=l {
            neg_e_pows.push(neg_e_pows[p - 1].multiply(&neg_e).unwrap());
        }
        let mut out = vec![Polynomial::<F>::zero(); shifted_rows.len()];
        for (b, q_b) in shifted_rows.iter().enumerate() {
            if q_b.is_zero() {
                continue;
            }
            for (a, out_a) in out.iter_mut().enumerate().take(b + 1) {
                let binom = binomial::<F>(b, a);
                if binom.is_zero() {
                    continue;
                }
                let term = q_b.multiply(&neg_e_pows[b - a]).unwrap().scaled(binom);
                out_a.add_assign(&term).unwrap();
            }
        }
        strip_trailing_zero_rows(&mut out);
        out
    }

    fn verify_root_recovery<F: FieldBuffer>(
        shifted_rows: &[Polynomial<F>],
        e: &Polynomial<F>,
        message: &Polynomial<F>,
        max_degree: usize,
    ) {
        let limits = RothRuckensteinLimits::new(4096, 64);
        let shifted_roots = roth_ruckenstein_roots(shifted_rows, max_degree, limits).unwrap();
        let recovered: Vec<Polynomial<F>> = shifted_roots
            .into_iter()
            .map(|r| r.add(e).unwrap())
            .collect();
        assert!(
            recovered.contains(message),
            "expected message {message:?} among recovered roots {recovered:?}"
        );
    }

    fn encode_message<F: FieldBuffer>(points: &[Elem<F>], message: &Polynomial<F>) -> Vec<Elem<F>> {
        points.iter().map(|&x| message.evaluate(x)).collect()
    }

    #[test]
    fn uniform_gs_reencode_gf8_arbitrary() {
        let n = 15usize;
        let k = 7usize;
        let s = 2usize;
        let l = 3usize;
        let d_bound = 20usize;
        let points: Vec<Elem<Gf8>> = (1..=n).map(|i| gf8(u8::try_from(i * 7).unwrap())).collect();
        let domain = EvaluationDomain::arbitrary(points.clone()).unwrap();
        let geometry = PreparedGeometry::from_domain(domain).unwrap();
        let mut geom_scratch = GeometryScratch::new();

        let prepared = PreparedUniformReencode::new(&geometry, k, s, l).unwrap();
        let mut scratch = UniformReencodeScratch::new();
        let bounds = InterpolationBounds::new(k - 1, l, d_bound);

        let message = Polynomial::<Gf8>::from_coefficients(&[
            gf8(0x11),
            gf8(0x23),
            gf8(0x45),
            gf8(0x00),
            gf8(0x79),
            gf8(0x9a),
            gf8(0xbc),
        ])
        .unwrap();
        let mut received = encode_message(&points, &message);
        // Corrupt 4 positions, mixing inside and outside J = 0..k.
        for &pos in &[0usize, 3, 8, 14] {
            received[pos] = received[pos].add(gf8(0x5a));
        }

        let mut output_rows = Vec::new();
        let mut shift_out = Polynomial::zero();
        let actual_deg = interpolate_uniform_reencode_into(
            &prepared,
            &geometry,
            &mut geom_scratch,
            &received,
            bounds,
            &mut scratch,
            &mut output_rows,
            &mut shift_out,
        )
        .unwrap();

        assert!(actual_deg <= d_bound);
        assert!(shift_out.degree().is_none_or(|d| d < k));
        for i in 0..n {
            let shifted_y = received[i].sub(shift_out.evaluate(points[i]));
            if i < k {
                assert!(shifted_y.is_zero());
            }
            assert_vanishes_with_multiplicity(&output_rows, points[i], shifted_y, s);
        }

        let unshifted = unshift_bivariate(&output_rows, &shift_out);
        assert_eq!(
            actual_weighted_degree(&unshifted, k - 1).unwrap(),
            actual_deg
        );
        for i in 0..n {
            assert_vanishes_with_multiplicity(&unshifted, points[i], received[i], s);
        }
        verify_root_recovery(&output_rows, &shift_out, &message, k - 1);

        // Also test high multiplicity s = 4, l = 6, D = 39 (tau = 5 errors) with scratch reuse.
        let s2 = 4usize;
        let l2 = 6usize;
        let d2 = 39usize;
        let prep2 = PreparedUniformReencode::new(&geometry, k, s2, l2).unwrap();
        let bounds2 = InterpolationBounds::new(k - 1, l2, d2);
        let mut received2 = encode_message(&points, &message);
        for &pos in &[1usize, 5, 7, 10, 13] {
            received2[pos] = received2[pos].add(gf8(0x3f));
        }
        let mut output_rows2 = Vec::new();
        let mut shift_out2 = Polynomial::zero();
        let deg2 = interpolate_uniform_reencode_into(
            &prep2,
            &geometry,
            &mut geom_scratch,
            &received2,
            bounds2,
            &mut scratch,
            &mut output_rows2,
            &mut shift_out2,
        )
        .unwrap();
        assert!(deg2 <= d2);
        for i in 0..n {
            let shifted_y = received2[i].sub(shift_out2.evaluate(points[i]));
            assert_vanishes_with_multiplicity(&output_rows2, points[i], shifted_y, s2);
        }
        verify_root_recovery(&output_rows2, &shift_out2, &message, k - 1);
    }

    #[test]
    fn uniform_gs_reencode_gf8_subspace_and_k1() {
        let domain = EvaluationDomain::<Gf8>::additive_subspace(16).unwrap();
        let geometry = PreparedGeometry::from_binary_domain(domain).unwrap();
        let mut geom_scratch = GeometryScratch::new();
        let points = geometry.points().to_vec();

        // n = 16, k = 8, s = 2, l = 3, w = 7, C = 48, D = 23 -> A(23, 3, 7) = 4*24 - 7*6 = 54 > 48, tau = 4.
        let k = 8usize;
        let s = 2usize;
        let l = 3usize;
        let d_bound = 23usize;
        let prepared = PreparedUniformReencode::new(&geometry, k, s, l).unwrap();
        let bounds = InterpolationBounds::new(k - 1, l, d_bound);
        let mut scratch = UniformReencodeScratch::new();

        let msg = Polynomial::<Gf8>::from_coefficients(&[
            gf8(1),
            gf8(2),
            gf8(4),
            gf8(8),
            gf8(16),
            gf8(32),
            gf8(64),
            gf8(128),
        ])
        .unwrap();
        let mut received = encode_message(&points, &msg);
        for &pos in &[2usize, 6, 9, 15] {
            received[pos] = received[pos].add(gf8(0x99));
        }

        let mut output_rows = Vec::new();
        let mut shift_out = Polynomial::zero();
        let actual_deg = interpolate_uniform_reencode_into(
            &prepared,
            &geometry,
            &mut geom_scratch,
            &received,
            bounds,
            &mut scratch,
            &mut output_rows,
            &mut shift_out,
        )
        .unwrap();
        assert!(actual_deg <= d_bound);
        verify_root_recovery(&output_rows, &shift_out, &msg, k - 1);

        // k = 1, w = 0 endpoint on the same 16-point domain.
        let prep_k1 = PreparedUniformReencode::new(&geometry, 1, 1, 2).unwrap();
        let bounds_k1 = InterpolationBounds::new(0, 2, 16);
        let msg_k1 = Polynomial::<Gf8>::constant(gf8(0x5c)).unwrap();
        let mut rec_k1 = encode_message(&points, &msg_k1);
        for cell in &mut rec_k1[1..=7] {
            *cell = cell.add(gf8(0x13));
        }
        let deg_k1 = interpolate_uniform_reencode_into(
            &prep_k1,
            &geometry,
            &mut geom_scratch,
            &rec_k1,
            bounds_k1,
            &mut scratch,
            &mut output_rows,
            &mut shift_out,
        )
        .unwrap();
        assert!(deg_k1 <= 16);
        verify_root_recovery(&output_rows, &shift_out, &msg_k1, 0);
    }

    #[test]
    fn uniform_gs_reencode_mersenne31() {
        let n = 12usize;
        let k = 5usize;
        let s = 2usize;
        let l = 3usize;
        let d_bound = 15usize;
        let points: Vec<Elem<Mersenne31>> = (1..=n)
            .map(|i| m31(u32::try_from(i * 13 + 5).unwrap()))
            .collect();
        let domain = EvaluationDomain::arbitrary(points.clone()).unwrap();
        let geometry = PreparedGeometry::from_domain(domain).unwrap();
        let mut geom_scratch = GeometryScratch::new();

        let prepared = PreparedUniformReencode::new(&geometry, k, s, l).unwrap();
        let mut scratch = UniformReencodeScratch::new();
        let bounds = InterpolationBounds::new(k - 1, l, d_bound);

        let message = Polynomial::<Mersenne31>::from_coefficients(&[
            m31(1_000_003),
            m31(42),
            m31(0),
            m31(987_654_321),
            m31(17),
        ])
        .unwrap();
        let mut received = encode_message(&points, &message);
        for (idx, &pos) in [0usize, 4, 7, 11].iter().enumerate() {
            received[pos] = received[pos].add(m31(100 + u32::try_from(idx).unwrap()));
        }

        let mut output_rows = Vec::new();
        let mut shift_out = Polynomial::zero();
        let actual_deg = interpolate_uniform_reencode_into(
            &prepared,
            &geometry,
            &mut geom_scratch,
            &received,
            bounds,
            &mut scratch,
            &mut output_rows,
            &mut shift_out,
        )
        .unwrap();

        assert!(actual_deg <= d_bound);
        assert!(shift_out.degree().is_none_or(|d| d < k));
        for i in 0..n {
            let shifted_y = received[i].sub(shift_out.evaluate(points[i]));
            if i < k {
                assert!(shifted_y.is_zero());
            }
            assert_vanishes_with_multiplicity(&output_rows, points[i], shifted_y, s);
        }

        let unshifted = unshift_bivariate(&output_rows, &shift_out);
        assert_eq!(
            actual_weighted_degree(&unshifted, k - 1).unwrap(),
            actual_deg
        );
        for i in 0..n {
            assert_vanishes_with_multiplicity(&unshifted, points[i], received[i], s);
        }
        verify_root_recovery(&output_rows, &shift_out, &message, k - 1);

        // Zero-error codeword reuse with the same scratch (r_tilde == 0).
        let clean = encode_message(&points, &message);
        let deg_clean = interpolate_uniform_reencode_into(
            &prepared,
            &geometry,
            &mut geom_scratch,
            &clean,
            bounds,
            &mut scratch,
            &mut output_rows,
            &mut shift_out,
        )
        .unwrap();
        assert_eq!(shift_out, message);
        assert!(deg_clean <= d_bound);
        verify_root_recovery(&output_rows, &shift_out, &message, k - 1);
    }

    #[test]
    fn uniform_gs_reencode_insufficient_space_preserves_outputs() {
        let n = 10usize;
        let k = 4usize;
        let s = 2usize;
        let l = 3usize;
        let points: Vec<Elem<Mersenne31>> =
            (1..=n).map(|i| m31(u32::try_from(i).unwrap())).collect();
        let domain = EvaluationDomain::arbitrary(points).unwrap();
        let geometry = PreparedGeometry::from_domain(domain).unwrap();
        let mut geom_scratch = GeometryScratch::new();
        let prepared = PreparedUniformReencode::new(&geometry, k, s, l).unwrap();
        let mut scratch = UniformReencodeScratch::new();

        let received: Vec<Elem<Mersenne31>> = (0..n)
            .map(|i| m31(u32::try_from(i * i + 1).unwrap()))
            .collect();
        let sentinel_poly =
            Polynomial::<Mersenne31>::from_coefficients(&[m31(99), m31(55)]).unwrap();
        let mut output_rows = vec![sentinel_poly.clone()];
        let mut shift_out = sentinel_poly.clone();

        // C = 10 * 3 = 30; D = 5, l = 3, w = 3 -> A(5, 3, 3) = 12 <= 30.
        let tight_bounds = InterpolationBounds::new(k - 1, l, 5);
        let err = interpolate_uniform_reencode_into(
            &prepared,
            &geometry,
            &mut geom_scratch,
            &received,
            tight_bounds,
            &mut scratch,
            &mut output_rows,
            &mut shift_out,
        )
        .unwrap_err();
        assert_eq!(
            err,
            Error::InsufficientInterpolationSpace {
                monomials: tight_bounds.monomials(),
                constraints: 30,
            }
        );
        assert_eq!(output_rows, vec![sentinel_poly.clone()]);
        assert_eq!(shift_out, sentinel_poly);
    }

    fn build_matrix_view<F: FieldBuffer>(
        rows: &[Vec<(Elem<F>, usize)>],
    ) -> (Vec<usize>, Vec<Multiplicity<F>>, usize, usize) {
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut entries = Vec::new();
        let mut cost = 0usize;
        let mut sum = 0usize;
        offsets.push(0);
        for row in rows {
            let mut sorted = row.clone();
            sorted.sort_unstable_by_key(|(sym, _)| sym.to_index());
            for (symbol, multiplicity) in sorted {
                assert!(multiplicity > 0);
                entries.push(Multiplicity {
                    symbol,
                    multiplicity,
                });
                cost += multiplicity * (multiplicity + 1) / 2;
                sum += multiplicity;
            }
            offsets.push(entries.len());
        }
        (offsets, entries, cost, sum)
    }

    fn run_kv_reencode_and_verify<F: FieldBuffer>(
        points: &[Elem<F>],
        rows: &[Vec<(Elem<F>, usize)>],
        k: usize,
        bounds: InterpolationBounds,
        message: &Polynomial<F>,
        scratch: &mut KvReencodeScratch<F>,
    ) {
        let (offsets, entries, cost, sum) = build_matrix_view(rows);
        let view = MatrixView::new_validated(&offsets, &entries, cost, sum);

        let mut output_rows = Vec::new();
        let mut shift_out = Polynomial::zero();
        let deg = interpolate_kv_reencode_into(
            points,
            view,
            k,
            bounds,
            scratch,
            &mut output_rows,
            &mut shift_out,
        )
        .unwrap()
        .expect("expected >= k active coordinates");

        assert!(deg <= bounds.weighted_degree());
        assert!(shift_out.degree().is_none_or(|d| d < k));
        assert_eq!(actual_weighted_degree(&output_rows, k - 1).unwrap(), deg);

        for (i, &x_i) in points.iter().enumerate() {
            let e_i = shift_out.evaluate(x_i);
            for &(sym, mult) in &rows[i] {
                let shifted_y = sym.sub(e_i);
                assert_vanishes_with_multiplicity(&output_rows, x_i, shifted_y, mult);
            }
        }

        let unshifted = unshift_bivariate(&output_rows, &shift_out);
        assert_eq!(actual_weighted_degree(&unshifted, k - 1).unwrap(), deg);
        for (i, &x_i) in points.iter().enumerate() {
            for &(sym, mult) in &rows[i] {
                assert_vanishes_with_multiplicity(&unshifted, x_i, sym, mult);
            }
        }
        verify_root_recovery(&output_rows, &shift_out, message, k - 1);
    }

    #[test]
    fn kv_reencode_gf8_with_secondary_symbols_on_j() {
        let n = 12usize;
        let k = 5usize;
        let points: Vec<Elem<Gf8>> = (1..=n).map(|i| gf8(u8::try_from(i * 9).unwrap())).collect();
        let message = Polynomial::<Gf8>::from_coefficients(&[
            gf8(0x12),
            gf8(0x34),
            gf8(0x56),
            gf8(0x78),
            gf8(0x9a),
        ])
        .unwrap();
        let cw = encode_message(&points, &message);

        // Put highest primary multiplicities at non-prefix coordinates {1, 3, 5, 7, 10},
        // WITH secondary symbols on J (e.g. coord 1 has (d_1, 3) AND (s_2, 2);
        // coord 7 has (d_7, 4) > l = 3 AND (s_2, 2)).
        let mut rows: Vec<Vec<(Elem<Gf8>, usize)>> = vec![Vec::new(); n];
        rows[0].push((cw[0], 1));
        rows[1].push((cw[1], 3));
        rows[1].push((cw[1].add(gf8(0x0f)), 2)); // secondary on J
        rows[2].push((cw[2].add(gf8(0x21)), 2)); // error outside J
        rows[3].push((cw[3], 3));
        rows[3].push((cw[3].add(gf8(0x44)), 1)); // secondary on J
        rows[4].push((cw[4], 2));
        rows[5].push((cw[5], 3));
        rows[6].push((cw[6], 1));
        rows[7].push((cw[7], 4)); // m_i > l = 3 on J
        rows[7].push((cw[7].add(gf8(0x88)), 2)); // secondary on J
        rows[8].push((cw[8].add(gf8(0x77)), 1)); // error outside J
        rows[9].push((cw[9], 2));
        rows[10].push((cw[10], 3));
        rows[11].push((cw[11], 2));

        // Total cost C:
        // 1 + (6+3) + 3 + (6+1) + 3 + 6 + 1 + (10+3) + 1 + 3 + 6 + 3 = 53.
        // Message weighted score = 1 + 3 + 0 + 3 + 2 + 3 + 1 + 4 + 0 + 2 + 3 + 2 = 24.
        // Choose l = 3, w = 4, D = 23 -> A(23, 3, 4) = 4*24 - 4*6 = 72 > 53, D = 23 < 24!
        let bounds = InterpolationBounds::new(k - 1, 3, 23);
        let mut scratch = KvReencodeScratch::new();
        run_kv_reencode_and_verify(&points, &rows, k, bounds, &message, &mut scratch);

        // Reuse the same scratch on a second instance (tie-breaking on equal multiplicities).
        let mut rows2: Vec<Vec<(Elem<Gf8>, usize)>> = vec![Vec::new(); n];
        for i in 0..n {
            if i == 2 || i == 9 {
                rows2[i].push((cw[i].add(gf8(0x19)), 1));
            } else {
                rows2[i].push((cw[i], 2));
            }
        }
        rows2[0].push((cw[0].add(gf8(0x33)), 2));
        // Cost = 10*3 + 2*1 + 3 = 35, score = 10*2 = 20, l = 3, D = 19 -> A(19, 3, 4) = 56 > 35.
        let bounds2 = InterpolationBounds::new(k - 1, 3, 19);
        run_kv_reencode_and_verify(&points, &rows2, k, bounds2, &message, &mut scratch);
    }

    #[test]
    fn kv_reencode_mersenne31_with_secondary_symbols_on_j() {
        let n = 12usize;
        let k = 5usize;
        let points: Vec<Elem<Mersenne31>> = (1..=n)
            .map(|i| m31(u32::try_from(i * 19 + 3).unwrap()))
            .collect();
        let message = Polynomial::<Mersenne31>::from_coefficients(&[
            m31(123_456),
            m31(789),
            m31(2_000_000_001),
            m31(55),
            m31(42),
        ])
        .unwrap();
        let cw = encode_message(&points, &message);

        // Place dominant multiplicities on non-prefix J = {0, 2, 4, 8, 11},
        // including secondary symbols on J and an empty row at coord 6.
        let mut rows: Vec<Vec<(Elem<Mersenne31>, usize)>> = vec![Vec::new(); n];
        rows[0].push((cw[0], 3));
        rows[0].push((cw[0].add(m31(7)), 2)); // secondary on J
        rows[1].push((cw[1], 2));
        rows[2].push((cw[2], 3));
        rows[2].push((cw[2].sub(m31(11)), 2)); // secondary on J
        rows[3].push((cw[3].add(m31(99)), 1)); // error outside J
        rows[4].push((cw[4], 3));
        rows[5].push((cw[5], 2));
        // rows[6] intentionally empty!
        rows[7].push((cw[7], 2));
        rows[8].push((cw[8], 4)); // m_i > l = 3 on J
        rows[8].push((cw[8].add(m31(5)), 1)); // secondary on J
        rows[9].push((cw[9], 2));
        rows[10].push((cw[10].sub(m31(13)), 1)); // error outside J
        rows[11].push((cw[11], 3));

        // Total cost = (6+3) + 3 + (6+3) + 1 + 6 + 3 + 0 + 3 + (10+1) + 3 + 1 + 6 = 52.
        // Message score = 3 + 2 + 3 + 0 + 3 + 2 + 0 + 2 + 4 + 2 + 0 + 3 = 24.
        // With l = 3, w = 4, D = 23 -> A(23, 3, 4) = 72 > 52, D = 23 < 24.
        let bounds = InterpolationBounds::new(k - 1, 3, 23);
        let mut scratch = KvReencodeScratch::new();
        run_kv_reencode_and_verify(&points, &rows, k, bounds, &message, &mut scratch);
    }

    #[test]
    fn kv_reencode_under_k_active_returns_none_and_preserves_outputs() {
        let n = 8usize;
        let k = 4usize;
        let points: Vec<Elem<Mersenne31>> = (1..=n)
            .map(|i| m31(u32::try_from(i * 3).unwrap()))
            .collect();

        // Only 3 active coordinates (< k = 4).
        let mut rows: Vec<Vec<(Elem<Mersenne31>, usize)>> = vec![Vec::new(); n];
        rows[1].push((m31(10), 2));
        rows[4].push((m31(20), 3));
        rows[7].push((m31(30), 1));

        let (offsets, entries, cost, sum) = build_matrix_view(&rows);
        let view = MatrixView::new_validated(&offsets, &entries, cost, sum);
        let bounds = InterpolationBounds::new(k - 1, 3, 12);

        let sentinel = Polynomial::<Mersenne31>::from_coefficients(&[m31(777)]).unwrap();
        let mut output_rows = vec![sentinel.clone()];
        let mut shift_out = sentinel.clone();
        let mut scratch = KvReencodeScratch::new();

        let res = interpolate_kv_reencode_into(
            &points,
            view,
            k,
            bounds,
            &mut scratch,
            &mut output_rows,
            &mut shift_out,
        )
        .unwrap();
        assert_eq!(res, None);
        assert_eq!(output_rows, vec![sentinel.clone()]);
        assert_eq!(shift_out, sentinel);
    }

    #[test]
    fn kv_reencode_edge_cases_k1_full_rate_and_insufficient_space() {
        // k = 1, w = 0.
        let points_k1: Vec<Elem<Gf8>> = (1_u8..=6).map(gf8).collect();
        let msg_k1 = Polynomial::<Gf8>::constant(gf8(0xab)).unwrap();
        let cw_k1 = encode_message(&points_k1, &msg_k1);
        let mut rows_k1: Vec<Vec<(Elem<Gf8>, usize)>> = vec![Vec::new(); 6];
        rows_k1[2].push((cw_k1[2], 2));
        rows_k1[2].push((gf8(0x01), 1));
        rows_k1[4].push((cw_k1[4], 2));
        rows_k1[5].push((gf8(0xcd), 1));
        let bounds_k1 = InterpolationBounds::new(0, 2, 4);
        let mut scratch_gf8 = KvReencodeScratch::new();
        run_kv_reencode_and_verify(
            &points_k1,
            &rows_k1,
            1,
            bounds_k1,
            &msg_k1,
            &mut scratch_gf8,
        );

        // k = n (full dimension), plus InsufficientInterpolationSpace preserving outputs.
        let n = 4usize;
        let points_full: Vec<Elem<Mersenne31>> = (1..=n)
            .map(|i| m31(u32::try_from(i * 5).unwrap()))
            .collect();
        let msg_full =
            Polynomial::<Mersenne31>::from_coefficients(&[m31(1), m31(2), m31(3), m31(4)]).unwrap();
        let cw_full = encode_message(&points_full, &msg_full);
        let mut rows_full: Vec<Vec<(Elem<Mersenne31>, usize)>> = vec![Vec::new(); n];
        for i in 0..n {
            rows_full[i].push((cw_full[i], 1));
        }
        let mut scratch_m31 = KvReencodeScratch::new();
        run_kv_reencode_and_verify(
            &points_full,
            &rows_full,
            n,
            InterpolationBounds::new(n - 1, 1, n - 1),
            &msg_full,
            &mut scratch_m31,
        );

        let (offsets, entries, cost, sum) = build_matrix_view(&rows_full);
        let view = MatrixView::new_validated(&offsets, &entries, cost, sum);
        let sentinel = Polynomial::<Mersenne31>::from_coefficients(&[m31(42)]).unwrap();
        let mut out = vec![sentinel.clone()];
        let mut shift = sentinel.clone();
        // D = 1 < n - 1 = 3 -> insufficient interpolation space.
        let err = interpolate_kv_reencode_into(
            &points_full,
            view,
            n,
            InterpolationBounds::new(n - 1, 1, 1),
            &mut scratch_m31,
            &mut out,
            &mut shift,
        )
        .unwrap_err();
        assert_eq!(
            err,
            Error::InsufficientInterpolationSpace {
                monomials: 2,
                constraints: cost,
            }
        );
        assert_eq!(out, vec![sentinel.clone()]);
        assert_eq!(shift, sentinel);

        // l == 0 (Y-degree zero) KV re-encoding.
        let mut l0_rows: Vec<Vec<(Elem<Mersenne31>, usize)>> = vec![Vec::new(); n];
        for i in 0..n {
            l0_rows[i].push((cw_full[i], 1));
        }
        let mut out_l0 = Vec::new();
        let mut shift_l0 = Polynomial::zero();
        let deg_l0 = interpolate_kv_reencode_into(
            &points_full,
            MatrixView::new_validated(
                &build_matrix_view(&l0_rows).0,
                &build_matrix_view(&l0_rows).1,
                n,
                n,
            ),
            2,
            InterpolationBounds::new(1, 0, n),
            &mut scratch_m31,
            &mut out_l0,
            &mut shift_l0,
        )
        .unwrap()
        .unwrap();
        assert_eq!(deg_l0, n);
        for (i, &x_i) in points_full.iter().enumerate() {
            assert_vanishes_with_multiplicity(
                &out_l0,
                x_i,
                cw_full[i].sub(shift_l0.evaluate(x_i)),
                1,
            );
        }
    }

    #[test]
    fn uniform_gs_reencode_goldilocks_ntt() {
        let n = 8usize;
        let k = 4usize;
        let s = 2usize;
        let l = 3usize;
        let d_bound = 11usize;
        let plan = NttPlan::<Goldilocks>::new(n);
        let geometry = PreparedGeometry::from_ntt(plan, goldi(3)).unwrap();
        let points = geometry.points().to_vec();
        let mut geom_scratch = GeometryScratch::new();
        let prepared = PreparedUniformReencode::new(&geometry, k, s, l).unwrap();
        let bounds = InterpolationBounds::new(k - 1, l, d_bound);
        let mut scratch = UniformReencodeScratch::new();

        let message = Polynomial::<Goldilocks>::from_coefficients(&[
            goldi(11),
            goldi(22),
            goldi(33),
            goldi(44),
        ])
        .unwrap();
        let mut received = encode_message(&points, &message);
        received[1] = received[1].add(goldi(999));
        received[6] = received[6].sub(goldi(777));

        let mut output_rows = Vec::new();
        let mut shift_out = Polynomial::zero();
        let actual_deg = interpolate_uniform_reencode_into(
            &prepared,
            &geometry,
            &mut geom_scratch,
            &received,
            bounds,
            &mut scratch,
            &mut output_rows,
            &mut shift_out,
        )
        .unwrap();
        assert!(actual_deg <= d_bound);
        for i in 0..n {
            let shifted_y = received[i].sub(shift_out.evaluate(points[i]));
            assert_vanishes_with_multiplicity(&output_rows, points[i], shifted_y, s);
        }
        verify_root_recovery(&output_rows, &shift_out, &message, k - 1);
    }
}
