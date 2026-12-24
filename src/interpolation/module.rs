//! Triangular interpolation module reduction via `polymat::ReductionWorkspace`.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::{Polynomial, binomial};
use polymat::{MatrixError, PolynomialMatrix, ReductionWorkspace};

use crate::domain::{GeometryScratch, PreparedGeometry};
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, checked_triangular};
use crate::interpolation::MatrixView;
use crate::params::InterpolationBounds;

use super::layers::LayerPlan;

/// Reusable scratch storage for general triangular and uniform module interpolation.
#[derive(Debug)]
pub(crate) struct ModuleScratch<F: FieldBuffer> {
    layers: LayerPlan<F>,
    mat: Option<PolynomialMatrix<F>>,
    reduction: ReductionWorkspace<F>,
    shifts: Vec<usize>,
    poly_row: Vec<Polynomial<F>>,
    next_row: Vec<Polynomial<F>>,
    temp: Polynomial<F>,
    g_powers: Vec<Polynomial<F>>,
    neg_r_powers: Vec<Polynomial<F>>,
}

impl<F: FieldBuffer> Default for ModuleScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: FieldBuffer> ModuleScratch<F> {
    /// Construct empty reusable module interpolation scratch.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            layers: LayerPlan::new(),
            mat: None,
            reduction: ReductionWorkspace::new(),
            shifts: Vec::new(),
            poly_row: Vec::new(),
            next_row: Vec::new(),
            temp: Polynomial::zero(),
            g_powers: Vec::new(),
            neg_r_powers: Vec::new(),
        }
    }
}

/// Interpolate a minimal `(1, y_weight)`-weighted-degree bivariate polynomial
/// satisfying the general CSR multiplicity `matrix` under `bounds`.
///
/// Leaves `output_rows` unchanged if `InsufficientInterpolationSpace` is
/// returned before extraction.
///
/// # Errors
///
/// Returns [`Error::InsufficientInterpolationSpace`], [`Error::GeometryOverflow`],
/// or [`Error::ReserveFailed`].
///
/// # Panics
///
/// Panics if `matrix.rows() != geometry.len()` or `geometry.len() == 0`.
#[track_caller]
pub(crate) fn interpolate_module_into<F: FieldBuffer>(
    geometry: &PreparedGeometry<F>,
    geom_scratch: &mut GeometryScratch<F>,
    matrix: MatrixView<'_, F>,
    bounds: InterpolationBounds,
    scratch: &mut ModuleScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    let n = geometry.len();
    assert_eq!(
        matrix.rows(),
        n,
        "interpolate_module_into: matrix rows {} do not match domain length {n}",
        matrix.rows()
    );
    assert!(
        n > 0,
        "interpolate_module_into: evaluation domain must be non-empty"
    );

    let l = bounds.y_degree();
    let w = bounds.y_weight();
    let dim = checked_add(l, 1, "interpolation module dimension")?;

    let ModuleScratch {
        layers,
        mat,
        reduction,
        shifts,
        poly_row,
        next_row,
        temp,
        ..
    } = scratch;

    layers.decompose(geometry, geom_scratch, matrix, l)?;

    // Check analytical lower bound: any nonzero Q of Y-degree d <= l has deg(q_d) >= deg(G_d).
    let mut min_possible_deg = u128::MAX;
    for d in 0..=l {
        let g_deg = layers.g_poly(d).degree().unwrap_or(0) as u128;
        let cand = (d as u128) * (w as u128) + g_deg;
        min_possible_deg = min_possible_deg.min(cand);
    }
    if min_possible_deg > bounds.weighted_degree() as u128 {
        return Err(Error::InsufficientInterpolationSpace {
            monomials: bounds.monomials(),
            constraints: matrix.cost(),
        });
    }

    prepare_shifts(shifts, dim, w)?;
    ensure_poly_vec(poly_row, dim, "module generator polynomial row")?;
    ensure_poly_vec(next_row, dim, "module generator next polynomial row")?;
    let matrix_ref = prepare_matrix(mat, dim)?;

    assemble_triangular_generators(matrix_ref, layers, poly_row, next_row, temp, l)?;

    let best_deg = reduce_and_extract(
        matrix_ref,
        shifts,
        reduction,
        bounds,
        matrix.cost(),
        output_rows,
    )?;
    debug_assert!(
        crate::interpolation::verify::verify_hasse_rows(output_rows, geometry.points(), matrix)
            .expect("verified module points and matrix geometry")
    );
    debug_assert_eq!(
        crate::interpolation::verify::actual_weighted_degree(output_rows, bounds.y_weight()),
        Some(best_deg)
    );
    Ok(best_deg)
}

fn assemble_triangular_generators<F: FieldBuffer>(
    matrix_ref: &mut PolynomialMatrix<F>,
    layers: &LayerPlan<F>,
    poly_row: &mut Vec<Polynomial<F>>,
    next_row: &mut Vec<Polynomial<F>>,
    temp: &mut Polynomial<F>,
    l: usize,
) -> Result<(), Error> {
    // j = 0: B_0(X, Y) = G_0(X).
    poly_row[0].set_coefficient(0, Elem::<F>::ONE)?;
    let g_0 = layers.g_poly(0);
    if !g_0.is_zero() {
        matrix_ref
            .assign_entry(0, 0, g_0)
            .map_err(|e| map_matrix_error::<F>(&e))?;
    }

    for j in 1..=l {
        let r_j = layers.r_poly(j - 1);
        if r_j.is_zero() {
            next_row[0].set_zero();
            for b in 1..=j {
                next_row[b].assign_packed(poly_row[b - 1].as_packed())?;
            }
        } else {
            if poly_row[0].is_zero() {
                next_row[0].set_zero();
            } else {
                r_j.multiply_into(&poly_row[0], &mut next_row[0])?;
                next_row[0].negate_assign();
            }
            for b in 1..j {
                next_row[b].assign_packed(poly_row[b - 1].as_packed())?;
                if !poly_row[b].is_zero() {
                    r_j.multiply_into(&poly_row[b], temp)?;
                    next_row[b].sub_assign(temp)?;
                }
            }
            next_row[j].assign_packed(poly_row[j - 1].as_packed())?;
        }
        core::mem::swap(poly_row, next_row);

        let g_j = layers.g_poly(j);
        if g_j.is_one() {
            for (b, entry) in poly_row.iter().enumerate().take(j + 1) {
                if !entry.is_zero() {
                    matrix_ref
                        .assign_entry(j, b, entry)
                        .map_err(|e| map_matrix_error::<F>(&e))?;
                }
            }
        } else {
            for (b, entry) in poly_row.iter().enumerate().take(j) {
                if !entry.is_zero() {
                    g_j.multiply_into(entry, temp)?;
                    matrix_ref
                        .assign_entry(j, b, temp)
                        .map_err(|e| map_matrix_error::<F>(&e))?;
                }
            }
            matrix_ref
                .assign_entry(j, j, g_j)
                .map_err(|e| map_matrix_error::<F>(&e))?;
        }
    }
    Ok(())
}

/// Interpolate a minimal `(1, y_weight)`-weighted-degree bivariate polynomial for
/// uniform `(points[i], received[i], multiplicity)` constraints via the
/// Lee–O'Sullivan module basis.
///
/// Leaves `output_rows` unchanged if `InsufficientInterpolationSpace` is
/// returned before extraction.
///
/// # Errors
///
/// Returns [`Error::InsufficientInterpolationSpace`], [`Error::GeometryOverflow`],
/// or [`Error::ReserveFailed`].
///
/// # Panics
///
/// Panics if `received.len() != geometry.len()` or `geometry.len() == 0`.
#[track_caller]
pub(crate) fn interpolate_uniform_module_into<F: FieldBuffer>(
    geometry: &PreparedGeometry<F>,
    geom_scratch: &mut GeometryScratch<F>,
    received: &[Elem<F>],
    multiplicity: usize,
    bounds: InterpolationBounds,
    scratch: &mut ModuleScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    let n = geometry.len();
    assert_eq!(
        received.len(),
        n,
        "interpolate_uniform_module_into: received length {} does not match domain length {n}",
        received.len()
    );
    assert!(
        n > 0,
        "interpolate_uniform_module_into: evaluation domain must be non-empty"
    );

    let l = bounds.y_degree();
    let max_r_pow = multiplicity.min(l);
    let max_r_plus_1 = checked_add(max_r_pow, 1, "uniform module R powers")?;
    ensure_poly_vec(
        &mut scratch.neg_r_powers,
        max_r_plus_1,
        "uniform module R powers",
    )?;
    if max_r_pow >= 1 {
        geometry.interpolate_into(received, geom_scratch, &mut scratch.neg_r_powers[1])?;
        scratch.neg_r_powers[1].negate_assign();
    }
    interpolate_uniform_module_core(
        geometry.points(),
        received,
        geometry.vanishing(),
        multiplicity,
        bounds,
        scratch,
        output_rows,
    )
}

/// Uniform Lee–O'Sullivan module interpolation over a precomputed vanishing
/// polynomial and received-word interpolant (used by erasure-punctured GS).
#[allow(clippy::too_many_arguments)]
#[track_caller]
pub(crate) fn interpolate_uniform_module_raw_into<F: FieldBuffer>(
    points: &[Elem<F>],
    received: &[Elem<F>],
    vanishing: &Polynomial<F>,
    r_poly: &Polynomial<F>,
    multiplicity: usize,
    bounds: InterpolationBounds,
    scratch: &mut ModuleScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    let n = points.len();
    assert_eq!(
        received.len(),
        n,
        "interpolate_uniform_module_raw_into: received length {} does not match points length {n}",
        received.len()
    );
    assert!(
        n > 0,
        "interpolate_uniform_module_raw_into: evaluation domain must be non-empty"
    );

    let max_r_pow = multiplicity.min(bounds.y_degree());
    let max_r_plus_1 = checked_add(max_r_pow, 1, "uniform module R powers")?;
    ensure_poly_vec(
        &mut scratch.neg_r_powers,
        max_r_plus_1,
        "uniform module R powers",
    )?;
    if max_r_pow >= 1 {
        scratch.neg_r_powers[1].assign_packed(r_poly.as_packed())?;
        scratch.neg_r_powers[1].negate_assign();
    }
    interpolate_uniform_module_core(
        points,
        received,
        vanishing,
        multiplicity,
        bounds,
        scratch,
        output_rows,
    )
}

/// Generalized Lee–O'Sullivan module interpolation for `<M, Y - R>^weight`
/// (used by Hermite multiplicity-weighted GS where `M = prod (X - a_i)^m`).
pub(crate) fn interpolate_hermite_module_into<F: FieldBuffer>(
    vanishing: &Polynomial<F>,
    r_poly: &Polynomial<F>,
    weight: usize,
    bounds: InterpolationBounds,
    scratch: &mut ModuleScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    let vanishing_deg = vanishing.degree().unwrap_or(0);
    assert!(
        vanishing_deg > 0,
        "interpolate_hermite_module_into: vanishing polynomial must have positive degree"
    );

    let max_r_pow = weight.min(bounds.y_degree());
    let max_r_plus_1 = checked_add(max_r_pow, 1, "hermite module R powers")?;
    ensure_poly_vec(
        &mut scratch.neg_r_powers,
        max_r_plus_1,
        "hermite module R powers",
    )?;
    if max_r_pow >= 1 {
        scratch.neg_r_powers[1].assign_packed(r_poly.as_packed())?;
        scratch.neg_r_powers[1].negate_assign();
    }
    interpolate_ideal_module_core(
        vanishing_deg,
        vanishing,
        weight,
        bounds,
        scratch,
        output_rows,
    )
}

/// Shared body after `scratch.neg_r_powers[1]` holds `-R(X)` (when `min(s, l) >= 1`).
fn interpolate_uniform_module_core<F: FieldBuffer>(
    points: &[Elem<F>],
    received: &[Elem<F>],
    vanishing: &Polynomial<F>,
    multiplicity: usize,
    bounds: InterpolationBounds,
    scratch: &mut ModuleScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    let best_deg = interpolate_ideal_module_core(
        points.len(),
        vanishing,
        multiplicity,
        bounds,
        scratch,
        output_rows,
    )?;
    debug_assert!(
        crate::interpolation::verify::verify_hasse_uniform(
            output_rows,
            points,
            received,
            multiplicity
        )
        .expect("verified uniform module points and received geometry")
    );
    Ok(best_deg)
}

fn interpolate_ideal_module_core<F: FieldBuffer>(
    vanishing_deg: usize,
    vanishing: &Polynomial<F>,
    multiplicity: usize,
    bounds: InterpolationBounds,
    scratch: &mut ModuleScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    let l = bounds.y_degree();
    let w = bounds.y_weight();
    let dim = checked_add(l, 1, "interpolation module dimension")?;
    let constraints = checked_mul(
        vanishing_deg,
        checked_triangular(multiplicity, "uniform constraints")?,
        "uniform constraints",
    )?;

    if multiplicity > l {
        let end_0 = (vanishing_deg as u128) * (multiplicity as u128);
        let end_l =
            (l as u128) * (w as u128) + (vanishing_deg as u128) * ((multiplicity - l) as u128);
        if end_0.min(end_l) > bounds.weighted_degree() as u128 {
            return Err(Error::InsufficientInterpolationSpace {
                monomials: bounds.monomials(),
                constraints,
            });
        }
    }

    let s_plus_1 = checked_add(multiplicity, 1, "uniform module G powers")?;
    let max_r_pow = multiplicity.min(l);

    let ModuleScratch {
        mat,
        reduction,
        shifts,
        temp,
        g_powers,
        neg_r_powers,
        ..
    } = scratch;

    prepare_shifts(shifts, dim, w)?;
    ensure_poly_vec(g_powers, s_plus_1, "uniform module G powers")?;

    if multiplicity >= 1 {
        g_powers[1].assign_packed(vanishing.as_packed())?;
    }
    fill_powers_from_one(g_powers, multiplicity)?;
    fill_powers_from_one(neg_r_powers, max_r_pow)?;

    let matrix_ref = prepare_matrix(mat, dim)?;
    assemble_uniform_generators(
        matrix_ref,
        g_powers,
        neg_r_powers,
        temp,
        multiplicity,
        l,
        dim,
    )?;

    let best_deg = reduce_and_extract(
        matrix_ref,
        shifts,
        reduction,
        bounds,
        constraints,
        output_rows,
    )?;
    debug_assert_eq!(
        crate::interpolation::verify::actual_weighted_degree(output_rows, bounds.y_weight()),
        Some(best_deg)
    );
    Ok(best_deg)
}

fn fill_powers_from_one<F: FieldBuffer>(
    powers: &mut [Polynomial<F>],
    max_exp: usize,
) -> Result<(), Error> {
    powers[0].set_coefficient(0, Elem::<F>::ONE)?;
    for m in 2..=max_exp {
        let (low, high) = powers.split_at_mut(m);
        if m.is_multiple_of(2) {
            low[m / 2].square_into(&mut high[0])?;
        } else {
            low[m - 1].multiply_into(&low[1], &mut high[0])?;
        }
    }
    Ok(())
}

fn assemble_uniform_generators<F: FieldBuffer>(
    matrix_ref: &mut PolynomialMatrix<F>,
    g_powers: &[Polynomial<F>],
    neg_r_powers: &[Polynomial<F>],
    temp: &mut Polynomial<F>,
    multiplicity: usize,
    l: usize,
    dim: usize,
) -> Result<(), Error> {
    for b in 0..multiplicity.min(dim) {
        let g_pow = &g_powers[multiplicity - b];
        for a in 0..b {
            let factor = binomial::<F>(b, a);
            let r_pow = &neg_r_powers[b - a];
            if factor.is_zero() || r_pow.is_zero() {
                continue;
            }
            g_pow.multiply_into(r_pow, temp)?;
            if !factor.is_one() {
                temp.scale_assign(factor);
            }
            matrix_ref
                .assign_entry(b, a, temp)
                .map_err(|e| map_matrix_error::<F>(&e))?;
        }
        matrix_ref
            .assign_entry(b, b, g_pow)
            .map_err(|e| map_matrix_error::<F>(&e))?;
    }

    for b in multiplicity..=l {
        for c in 0..multiplicity {
            let a = b - multiplicity + c;
            let factor = binomial::<F>(multiplicity, c);
            let r_pow = &neg_r_powers[multiplicity - c];
            if factor.is_zero() || r_pow.is_zero() {
                continue;
            }
            if factor.is_one() {
                matrix_ref
                    .assign_entry(b, a, r_pow)
                    .map_err(|e| map_matrix_error::<F>(&e))?;
            } else {
                temp.assign_packed(r_pow.as_packed())?;
                temp.scale_assign(factor);
                matrix_ref
                    .assign_entry(b, a, temp)
                    .map_err(|e| map_matrix_error::<F>(&e))?;
            }
        }
        matrix_ref
            .assign_entry(b, b, &neg_r_powers[0])
            .map_err(|e| map_matrix_error::<F>(&e))?;
    }
    Ok(())
}

fn reduce_and_extract<F: FieldBuffer>(
    mat: &mut PolynomialMatrix<F>,
    shifts: &[usize],
    reduction: &mut ReductionWorkspace<F>,
    bounds: InterpolationBounds,
    constraints: usize,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    let (rows, cols) = mat.shape();
    for r in 0..rows {
        let row = mat.row(r).expect("valid row index");
        for (c, entry) in row.iter().enumerate() {
            if let Some(deg) = entry.degree() {
                checked_add(deg, shifts[c], "module shifted degree")?;
            }
        }
    }

    mat.reduce_weak_popov_scratch(shifts, reduction)
        .map_err(|e| map_matrix_error::<F>(&e))?;

    let mut best: Option<(usize, usize, usize)> = None;
    for r in 0..rows {
        let row = mat.row(r).expect("valid row index");
        let mut row_lead: Option<(usize, usize)> = None;
        for (c, entry) in row.iter().enumerate().take(cols) {
            let Some(deg) = entry.degree() else {
                continue;
            };
            let shifted = checked_add(deg, shifts[c], "module shifted degree")?;
            if row_lead
                .is_none_or(|(best_shifted, best_col)| (shifted, c) > (best_shifted, best_col))
            {
                row_lead = Some((shifted, c));
            }
        }
        if let Some((row_deg, row_col)) = row_lead
            && best.is_none_or(|(_, best_deg, best_col)| (row_deg, row_col) < (best_deg, best_col))
        {
            best = Some((r, row_deg, row_col));
        }
    }

    let Some((best_row, best_deg, _)) = best else {
        return Err(Error::InsufficientInterpolationSpace {
            monomials: bounds.monomials(),
            constraints,
        });
    };

    if best_deg > bounds.weighted_degree() {
        return Err(Error::InsufficientInterpolationSpace {
            monomials: bounds.monomials(),
            constraints,
        });
    }

    let row = mat.row(best_row).expect("valid best row index");
    let active_len = row
        .iter()
        .rposition(|poly| !poly.is_zero())
        .map_or(0, |idx| idx + 1);
    if output_rows.len() < active_len {
        let extra = active_len - output_rows.len();
        let bytes = checked_mul(
            active_len,
            core::mem::size_of::<Polynomial<F>>(),
            "interpolation output rows",
        )?;
        output_rows
            .try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
        output_rows.resize_with(active_len, Polynomial::zero);
    } else if output_rows.len() > active_len {
        output_rows.truncate(active_len);
    }
    for (dst, src) in output_rows.iter_mut().zip(&row[..active_len]) {
        dst.assign_packed(src.as_packed())?;
    }
    Ok(best_deg)
}

#[inline]
fn map_matrix_error<F: FieldBuffer>(error: &MatrixError) -> Error {
    Error::from_matrix_error(error, F::BYTES, core::mem::size_of::<Polynomial<F>>())
}

fn prepare_shifts(shifts: &mut Vec<usize>, dim: usize, y_weight: usize) -> Result<(), Error> {
    shifts.clear();
    if shifts.capacity() < dim {
        let extra = dim;
        let bytes = checked_mul(dim, core::mem::size_of::<usize>(), "module shift vector")?;
        shifts
            .try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    for col in 0..dim {
        shifts.push(checked_mul(col, y_weight, "module column shift")?);
    }
    Ok(())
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
    Ok(slot.as_mut().expect("module matrix initialized"))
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

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use butterfly_fft::ntt::NttPlan;
    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::{Goldilocks, Mersenne31};
    use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
    use poly_ring::eval::EvaluationDomain;
    use poly_ring::poly::{BivariatePolynomial, Polynomial, binomial};

    use super::*;
    use crate::interpolation::Multiplicity;

    type Gf8B = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn gf8(raw: u8) -> Elem<Gf8B> {
        Gf8B::decode(&[raw])
    }

    fn m31(raw: u32) -> Elem<Mersenne31> {
        Elem::<Mersenne31>::from_raw(raw)
    }

    fn gl(raw: u64) -> Elem<Goldilocks> {
        Elem::<Goldilocks>::from_raw(raw)
    }

    fn csr_buffers<F: FieldBuffer>(
        rows: &[&[(Elem<F>, usize)]],
    ) -> (Vec<usize>, Vec<Multiplicity<F>>, usize, usize) {
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut entries = Vec::new();
        let mut cost = 0usize;
        let mut sum = 0usize;
        offsets.push(0);
        for row in rows {
            let mut sorted: Vec<(Elem<F>, usize)> = row.to_vec();
            sorted.sort_by_key(|(sym, _)| sym.to_index());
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

    /// Independent local scalar Hasse evaluator `D^[u, v] Q(x, y)` using
    /// explicit coefficient loops and `binomial::<F>`.
    fn scalar_hasse_eval<F: FieldBuffer>(
        rows: &[Polynomial<F>],
        x: Elem<F>,
        y: Elem<F>,
        u: usize,
        v: usize,
    ) -> Elem<F> {
        let mut total = Elem::<F>::ZERO;
        let mut y_pow = Elem::<F>::ONE;
        for (b, poly_b) in rows.iter().enumerate().skip(v) {
            let y_binom = binomial::<F>(b, v);
            if !y_binom.is_zero() && !poly_b.is_zero() {
                let max_a = poly_b.degree().unwrap_or(0);
                if max_a >= u {
                    let mut x_sum = Elem::<F>::ZERO;
                    let mut x_pow = Elem::<F>::ONE;
                    for a in u..=max_a {
                        let x_binom = binomial::<F>(a, u);
                        let coeff = poly_b.coefficient(a);
                        if !x_binom.is_zero() && !coeff.is_zero() {
                            x_sum = x_sum.add(coeff.mul(x_binom).mul(x_pow));
                        }
                        x_pow = x_pow.mul(x);
                    }
                    total = total.add(x_sum.mul(y_binom).mul(y_pow));
                }
            }
            y_pow = y_pow.mul(y);
        }
        total
    }

    fn verify_output_and_hasse<F: FieldBuffer>(
        points: &[Elem<F>],
        matrix: MatrixView<'_, F>,
        bounds: InterpolationBounds,
        output_rows: &[Polynomial<F>],
        reported_deg: usize,
        scratch: &ModuleScratch<F>,
    ) {
        assert!(!output_rows.is_empty(), "output must be nonzero");
        assert!(
            !output_rows.last().expect("nonempty").is_zero(),
            "trailing zero polynomials must be stripped"
        );
        let y_deg = output_rows.len() - 1;
        assert!(y_deg <= bounds.y_degree());

        let mut actual_wdeg = 0usize;
        for (c, poly) in output_rows.iter().enumerate() {
            if let Some(d) = poly.degree() {
                actual_wdeg = actual_wdeg.max(d + c * bounds.y_weight());
            }
        }
        assert_eq!(actual_wdeg, reported_deg);
        assert!(reported_deg <= bounds.weighted_degree());

        // Check weak-Popov invariant on reduced matrix in scratch.
        let mat = scratch.mat.as_ref().expect("reduced matrix present");
        let (rows, cols) = mat.shape();
        let mut seen_cols = vec![false; cols];
        for r in 0..rows {
            let row = mat.row(r).unwrap();
            let mut lead: Option<(usize, usize)> = None;
            for (c, entry) in row.iter().enumerate() {
                if let Some(d) = entry.degree() {
                    let shifted = d + c * bounds.y_weight();
                    if lead.is_none_or(|(bd, bc)| (shifted, c) > (bd, bc)) {
                        lead = Some((shifted, c));
                    }
                }
            }
            if let Some((_, lead_col)) = lead {
                assert!(
                    !seen_cols[lead_col],
                    "reduced matrix is not in weak Popov form: duplicate leading col {lead_col}"
                );
                seen_cols[lead_col] = true;
            }
        }

        // Check every Hasse constraint up to multiplicity via independent scalar evaluator
        // AND cross-check against poly_ring::BivariatePolynomial::hasse_discrepancy.
        let bi = BivariatePolynomial::from_y_coefficients(output_rows.to_vec());
        for (i, &x_i) in points.iter().enumerate() {
            for entry in matrix.row(i).unwrap() {
                for total_order in 0..entry.multiplicity {
                    for v in 0..=total_order {
                        let u = total_order - v;
                        let val = scalar_hasse_eval(output_rows, x_i, entry.symbol, u, v);
                        assert!(
                            val.is_zero(),
                            "scalar Hasse violation at coord {i}, order ({u}, {v})"
                        );
                        assert!(
                            bi.hasse_discrepancy(x_i, entry.symbol, u, v).is_zero(),
                            "BivariatePolynomial Hasse violation at coord {i}, order ({u}, {v})"
                        );
                    }
                }
            }
        }
    }

    fn verify_uniform<F: FieldBuffer>(
        geometry: &PreparedGeometry<F>,
        received: &[Elem<F>],
        multiplicity: usize,
        bounds: InterpolationBounds,
        planted_message: Option<&Polynomial<F>>,
    ) {
        let mut geom_scratch = GeometryScratch::new();
        let mut scratch = ModuleScratch::new();
        let mut uniform_rows = Vec::new();
        let deg_u = interpolate_uniform_module_into(
            geometry,
            &mut geom_scratch,
            received,
            multiplicity,
            bounds,
            &mut scratch,
            &mut uniform_rows,
        )
        .unwrap();

        let row_vecs: Vec<[(Elem<F>, usize); 1]> =
            received.iter().map(|&y| [(y, multiplicity)]).collect();
        let row_refs: Vec<&[(Elem<F>, usize)]> = if multiplicity == 0 {
            vec![&[]; received.len()]
        } else {
            row_vecs
                .iter()
                .map(<[(Elem<F>, usize); 1]>::as_slice)
                .collect()
        };
        let (offsets, entries, cost, sum) = csr_buffers(&row_refs);
        let view = MatrixView::new_validated(&offsets, &entries, cost, sum);

        verify_output_and_hasse(
            geometry.points(),
            view,
            bounds,
            &uniform_rows,
            deg_u,
            &scratch,
        );

        let mut gen_scratch = ModuleScratch::new();
        let mut gen_rows = Vec::new();
        let deg_g = interpolate_module_into(
            geometry,
            &mut geom_scratch,
            view,
            bounds,
            &mut gen_scratch,
            &mut gen_rows,
        )
        .unwrap();
        verify_output_and_hasse(
            geometry.points(),
            view,
            bounds,
            &gen_rows,
            deg_g,
            &gen_scratch,
        );
        assert_eq!(deg_u, deg_g);
        assert_eq!(uniform_rows, gen_rows);

        if let Some(msg) = planted_message {
            let bi = BivariatePolynomial::from_y_coefficients(uniform_rows);
            assert!(bi.has_root(msg).unwrap());
        }
    }

    #[test]
    fn uniform_gs_gf8_s_eq_l_and_l_gt_s_and_s_gt_l() {
        // n = 8, k = 3 (w = 2), additive subspace
        let domain = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
        let geometry = PreparedGeometry::from_binary_domain(domain).unwrap();
        let msg = Polynomial::<Gf8B>::from_coefficients(&[gf8(5), gf8(17), gf8(99)]).unwrap();
        let mut received = msg.evaluate_many(geometry.points()).unwrap();
        // Inject 2 errors (radius 2: n=8, k=3, t=2 -> guaranteed by GS!).
        received[0] = received[0].add(gf8(42));
        received[5] = received[5].add(gf8(77));

        // s = 1, l = 1 (s == l), D = 5: A(5, 1) = 6 + 4 = 10 > C = 8
        verify_uniform(
            &geometry,
            &received,
            1,
            InterpolationBounds::new(2, 1, 5),
            Some(&msg),
        );

        // s = 2, l = 3 (l > s), D = 11: A(11, 3) = 12 + 10 + 8 + 6 = 36 > C = 24
        verify_uniform(
            &geometry,
            &received,
            2,
            InterpolationBounds::new(2, 3, 11),
            Some(&msg),
        );

        // s = 3, l = 2 (s > l), D = 19: check module still builds valid weak-Popov basis!
        verify_uniform(
            &geometry,
            &received,
            3,
            InterpolationBounds::new(2, 2, 19),
            None,
        );

        // Zero multiplicity edge case
        verify_uniform(
            &geometry,
            &received,
            0,
            InterpolationBounds::new(2, 2, 0),
            None,
        );

        // All-zero received word (R == 0 fast path)
        let zeros = vec![Elem::<Gf8B>::ZERO; 8];
        verify_uniform(
            &geometry,
            &zeros,
            2,
            InterpolationBounds::new(2, 3, 11),
            Some(&Polynomial::zero()),
        );
    }

    #[test]
    fn uniform_gs_mersenne31_and_k_eq_1_and_ntt() {
        // Prime field Mersenne31: n = 7, k = 3 (w = 2), 2 errors
        let points: Vec<_> = (1..=7).map(m31).collect();
        let domain = EvaluationDomain::<Mersenne31>::arbitrary(points).unwrap();
        let geometry = PreparedGeometry::from_domain(domain).unwrap();
        let msg =
            Polynomial::<Mersenne31>::from_coefficients(&[m31(11), m31(29), m31(103)]).unwrap();
        let mut received = msg.evaluate_many(geometry.points()).unwrap();
        received[1] = received[1].add(m31(5));
        received[6] = received[6].add(m31(19));

        // s = 2, l = 2 (s == l), D = 10: A(10, 2) = 11 + 9 + 7 = 27 > C = 21
        // Notice C(2, 1) = 2 != 0 and signs (Y - R), (X - x_i) matter over M31!
        verify_uniform(
            &geometry,
            &received,
            2,
            InterpolationBounds::new(2, 2, 10),
            Some(&msg),
        );

        // s = 2, l = 4 (l > s), D = 9: A(9, 4) = 10 + 8 + 6 + 4 + 2 = 30 > C = 21; s * (7 - 2) = 10 > 9
        verify_uniform(
            &geometry,
            &received,
            2,
            InterpolationBounds::new(2, 4, 9),
            Some(&msg),
        );

        // s = 3, l = 4 over M31 (exercises C(3, 1)=3, C(3, 2)=3, and (-R)^3)
        // n = 7, C = 7 * 6 = 42, w = 2, l = 4, D = 14: A(14, 4) = 15 + 13 + 11 + 9 + 7 = 55 > 42, s*(7-2)=15 > 14
        verify_uniform(
            &geometry,
            &received,
            3,
            InterpolationBounds::new(2, 4, 14),
            Some(&msg),
        );

        // s = 4, l = 2 (s > l) over M31
        verify_uniform(
            &geometry,
            &received,
            4,
            InterpolationBounds::new(2, 2, 22),
            None,
        );

        // y_degree = 0 edge case over M31 (s = 2, l = 0, D = 14)
        verify_uniform(
            &geometry,
            &received,
            2,
            InterpolationBounds::new(2, 0, 14),
            None,
        );

        // k = 1 (y_weight = 0) over Mersenne31
        let const_msg = Polynomial::<Mersenne31>::from_coefficients(&[m31(42)]).unwrap();
        let mut const_rx = const_msg.evaluate_many(geometry.points()).unwrap();
        const_rx[0] = m31(1);
        const_rx[2] = m31(2);
        const_rx[4] = m31(3);
        verify_uniform(
            &geometry,
            &const_rx,
            2,
            InterpolationBounds::new(0, 3, 7),
            Some(&const_msg),
        );

        // Multiplicative NTT coset over Goldilocks: n = 8, k = 3
        let plan = NttPlan::<Goldilocks>::new(8);
        let shift = gl(7);
        let ntt_geom = PreparedGeometry::from_ntt(plan, shift).unwrap();
        let g_msg = Polynomial::<Goldilocks>::from_coefficients(&[gl(3), gl(14), gl(159)]).unwrap();
        let mut g_rx = g_msg.evaluate_many(ntt_geom.points()).unwrap();
        g_rx[3] = g_rx[3].add(gl(111));
        g_rx[7] = g_rx[7].add(gl(222));
        verify_uniform(
            &ntt_geom,
            &g_rx,
            2,
            InterpolationBounds::new(2, 3, 11),
            Some(&g_msg),
        );
    }

    #[test]
    fn nonuniform_multi_symbol_kv_gf8_and_m31() {
        // GF(2^8): n = 8, k = 3 (w = 2), multiple symbols at same coord + 0-multiplicity coords
        let domain = EvaluationDomain::<Gf8B>::additive_subspace(8).unwrap();
        let geometry = PreparedGeometry::from_binary_domain(domain).unwrap();
        let msg = Polynomial::<Gf8B>::from_coefficients(&[gf8(19), gf8(23), gf8(41)]).unwrap();
        let cw = msg.evaluate_many(geometry.points()).unwrap();

        let r0 = [
            (cw[0], 3),
            (gf8(cw[0].to_raw() ^ 1), 2),
            (gf8(cw[0].to_raw() ^ 2), 1),
        ];
        let r1: [(Elem<Gf8B>, usize); 0] = [];
        let r2 = [(cw[2], 2), (gf8(cw[2].to_raw() ^ 5), 1)];
        let r3 = [(cw[3], 2)];
        let r4: [(Elem<Gf8B>, usize); 0] = [];
        let r5 = [(gf8(cw[5].to_raw() ^ 9), 2), (cw[5], 1)];
        let r6 = [(cw[6], 3)];
        let r7 = [(cw[7], 2)];
        let row_refs: [&[(Elem<Gf8B>, usize)]; 8] = [&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7];
        let (offsets, entries, cost, sum) = csr_buffers(&row_refs);
        let view = MatrixView::new_validated(&offsets, &entries, cost, sum);
        // C = 6+3+1 + 3+1 + 3 + 3+1 + 6 + 3 = 30.
        // Score of msg = 3 + 0 + 2 + 2 + 0 + 1 + 3 + 2 = 13.
        // l = 4, D = 12 -> A(12, 4) = 13 + 11 + 9 + 7 + 5 = 45 > 30, and score 13 > D=12!
        let bounds = InterpolationBounds::new(2, 4, 12);
        let mut geom_scratch = GeometryScratch::new();
        let mut scratch = ModuleScratch::new();
        let mut output_rows = Vec::new();
        let deg = interpolate_module_into(
            &geometry,
            &mut geom_scratch,
            view,
            bounds,
            &mut scratch,
            &mut output_rows,
        )
        .unwrap();
        verify_output_and_hasse(geometry.points(), view, bounds, &output_rows, deg, &scratch);
        assert!(
            BivariatePolynomial::from_y_coefficients(output_rows)
                .has_root(&msg)
                .unwrap()
        );

        // Mersenne31: n = 6, k = 2 (w = 1), includes x = 0, multi-symbol + empty rows + tall tower
        let points: Vec<_> = (0..6).map(m31).collect();
        let m_domain = EvaluationDomain::<Mersenne31>::arbitrary(points).unwrap();
        let m_geom = PreparedGeometry::from_domain(m_domain).unwrap();
        let m_msg = Polynomial::<Mersenne31>::from_coefficients(&[m31(7), m31(13)]).unwrap();
        let m_cw = m_msg.evaluate_many(m_geom.points()).unwrap();

        let m0 = [(m_cw[0], 3), (m_cw[0].add(m31(1)), 2)];
        let m1: [(Elem<Mersenne31>, usize); 0] = [];
        let m2 = [
            (m_cw[2], 2),
            (m_cw[2].add(m31(3)), 2),
            (m_cw[2].add(m31(7)), 1),
        ];
        let m3 = [(m_cw[3], 3)];
        let m4 = [(m_cw[4].add(m31(9)), 2)];
        let m5 = [(m_cw[5], 2)];
        let m_refs: [&[(Elem<Mersenne31>, usize)]; 6] = [&m0, &m1, &m2, &m3, &m4, &m5];
        let (m_off, m_ent, m_cost, m_sum) = csr_buffers(&m_refs);
        let m_view = MatrixView::new_validated(&m_off, &m_ent, m_cost, m_sum);
        // C = 6+3 + 3+3+1 + 6 + 3 + 3 = 28.
        // Score of m_msg = 3 + 0 + 2 + 3 + 0 + 2 = 10.
        // w = 1, l = 5, D = 9 -> A(9, 5) = 10+9+8+7+6+5 = 45 > 28, score 10 > 9!
        let m_bounds = InterpolationBounds::new(1, 5, 9);
        let mut m_geom_scratch = GeometryScratch::new();
        let mut m_scratch = ModuleScratch::new();
        let mut m_out = Vec::new();
        let m_deg = interpolate_module_into(
            &m_geom,
            &mut m_geom_scratch,
            m_view,
            m_bounds,
            &mut m_scratch,
            &mut m_out,
        )
        .unwrap();
        verify_output_and_hasse(m_geom.points(), m_view, m_bounds, &m_out, m_deg, &m_scratch);
        assert!(
            BivariatePolynomial::from_y_coefficients(m_out)
                .has_root(&m_msg)
                .unwrap()
        );
    }

    #[test]
    fn insufficient_space_leaves_output_unchanged_and_scratch_reuses_buffers() {
        let domain = EvaluationDomain::<Gf8B>::additive_subspace(4).unwrap();
        let geometry = PreparedGeometry::from_binary_domain(domain).unwrap();
        let mut geom_scratch = GeometryScratch::new();
        let mut scratch = ModuleScratch::new();

        let sentinel = Polynomial::<Gf8B>::from_coefficients(&[gf8(77), gf8(88)]).unwrap();
        let mut output_rows = vec![sentinel.clone()];

        let rx = [gf8(1), gf8(2), gf8(3), gf8(4)];
        // s = 2, l = 1, D = 3: impossible (C = 12, A(3, 1) = 4 + 3 = 7)
        let tight = InterpolationBounds::new(1, 1, 3);
        let err = interpolate_uniform_module_into(
            &geometry,
            &mut geom_scratch,
            &rx,
            2,
            tight,
            &mut scratch,
            &mut output_rows,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InsufficientInterpolationSpace { .. }));
        assert_eq!(output_rows, vec![sentinel.clone()]);

        // Same check on general module path.
        let g0 = [(gf8(1), 2)];
        let g1 = [(gf8(2), 2)];
        let g2 = [(gf8(3), 2)];
        let g3 = [(gf8(4), 2)];
        let (off, ent, cost, sum) = csr_buffers(&[&g0, &g1, &g2, &g3]);
        let view = MatrixView::new_validated(&off, &ent, cost, sum);
        let err_gen = interpolate_module_into(
            &geometry,
            &mut geom_scratch,
            view,
            tight,
            &mut scratch,
            &mut output_rows,
        )
        .unwrap_err();
        assert!(matches!(
            err_gen,
            Error::InsufficientInterpolationSpace { .. }
        ));
        assert_eq!(output_rows, vec![sentinel]);
    }

    #[test]
    fn scratch_reuses_buffers_across_varying_y_degree() {
        let domain = EvaluationDomain::<Gf8B>::additive_subspace(4).unwrap();
        let geometry = PreparedGeometry::from_binary_domain(domain).unwrap();
        let mut geom_scratch = GeometryScratch::new();
        let mut scratch = ModuleScratch::new();
        let mut output_rows = Vec::new();

        let g0 = [(gf8(1), 2)];
        let g1 = [(gf8(2), 2)];
        let g2 = [(gf8(3), 2)];
        let g3 = [(gf8(4), 2)];
        let (off, ent, cost, sum) = csr_buffers(&[&g0, &g1, &g2, &g3]);
        let view = MatrixView::new_validated(&off, &ent, cost, sum);

        // Warm up with feasible bounds, then replay on changed frame reusing scratch.
        let feasible = InterpolationBounds::new(1, 3, 6);
        let deg1 = interpolate_module_into(
            &geometry,
            &mut geom_scratch,
            view,
            feasible,
            &mut scratch,
            &mut output_rows,
        )
        .unwrap();
        verify_output_and_hasse(
            geometry.points(),
            view,
            feasible,
            &output_rows,
            deg1,
            &scratch,
        );

        let h0 = [(gf8(5), 2), (gf8(9), 1)];
        let h1: [(Elem<Gf8B>, usize); 0] = [];
        let h2 = [(gf8(11), 2)];
        let h3 = [(gf8(13), 1)];
        let (off2, ent2, cost2, sum2) = csr_buffers(&[&h0, &h1, &h2, &h3]);
        let view2 = MatrixView::new_validated(&off2, &ent2, cost2, sum2);
        let deg2 = interpolate_module_into(
            &geometry,
            &mut geom_scratch,
            view2,
            feasible,
            &mut scratch,
            &mut output_rows,
        )
        .unwrap();
        verify_output_and_hasse(
            geometry.points(),
            view2,
            feasible,
            &output_rows,
            deg2,
            &scratch,
        );

        // Resize cached PolynomialMatrix across varying y_degree: l=5 then l=0 (on empty matrix).
        let bigger_l = InterpolationBounds::new(1, 5, 6);
        let deg3 = interpolate_module_into(
            &geometry,
            &mut geom_scratch,
            view2,
            bigger_l,
            &mut scratch,
            &mut output_rows,
        )
        .unwrap();
        verify_output_and_hasse(
            geometry.points(),
            view2,
            bigger_l,
            &output_rows,
            deg3,
            &scratch,
        );

        let empty_refs: [&[(Elem<Gf8B>, usize)]; 4] = [&[], &[], &[], &[]];
        let (e_off, e_ent, e_cost, e_sum) = csr_buffers(&empty_refs);
        let empty_view = MatrixView::new_validated(&e_off, &e_ent, e_cost, e_sum);
        let deg4 = interpolate_module_into(
            &geometry,
            &mut geom_scratch,
            empty_view,
            InterpolationBounds::new(1, 0, 0),
            &mut scratch,
            &mut output_rows,
        )
        .unwrap();
        assert_eq!(deg4, 0);
        assert_eq!(output_rows.len(), 1);
        assert!(output_rows[0].is_one());
    }
}
