//! Characteristic-exact packed Kötter interpolation and incremental local jets.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, checked_triangular};
use crate::interpolation::MatrixView;
use crate::interpolation::verify::{
    actual_weighted_degree, verify_hasse_rows, verify_hasse_uniform,
};
use crate::params::InterpolationBounds;

/// Reusable scratch buffers for invariant-preserving packed Kötter interpolation.
#[derive(Debug)]
pub(crate) struct KoetterScratch<F: FieldBuffer> {
    rows: usize,
    stride: usize,
    basis: Vec<Polynomial<F>>,
    row_shifted_deg: Vec<usize>,
    row_leading_col: Vec<usize>,
    jets: Vec<Elem<F>>,
    deltas: Vec<Elem<F>>,
    x_jet: Vec<Elem<F>>,
    temp_poly: Polynomial<F>,
}

impl<F: FieldBuffer> Default for KoetterScratch<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: FieldBuffer> KoetterScratch<F> {
    /// Construct an empty reusable Kötter scratch workspace without allocating.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            rows: 0,
            stride: 0,
            basis: Vec::new(),
            row_shifted_deg: Vec::new(),
            row_leading_col: Vec::new(),
            jets: Vec::new(),
            deltas: Vec::new(),
            x_jet: Vec::new(),
            temp_poly: Polynomial::zero(),
        }
    }

    fn prepare(
        &mut self,
        bounds: InterpolationBounds,
        constraints: usize,
        max_multiplicity: usize,
    ) -> Result<(), Error> {
        if constraints >= bounds.monomials() {
            return Err(Error::InsufficientInterpolationSpace {
                monomials: bounds.monomials(),
                constraints,
            });
        }
        let _ = checked_add(
            bounds.weighted_degree(),
            constraints,
            "koetter weighted degree",
        )?;
        let y_weight = bounds.y_weight();
        let effective_l = bounds
            .weighted_degree()
            .checked_div(y_weight)
            .map_or(bounds.y_degree(), |q| bounds.y_degree().min(q));
        let num_rows = checked_add(effective_l, 1, "koetter basis rows")?;
        let basis_len = checked_mul(num_rows, num_rows, "koetter basis polynomials")?;

        if self.basis.len() < basis_len {
            let extra = basis_len - self.basis.len();
            let bytes = checked_mul(
                basis_len,
                core::mem::size_of::<Polynomial<F>>(),
                "koetter basis polynomials",
            )?;
            self.basis
                .try_reserve_exact(extra)
                .map_err(|_| Error::ReserveFailed { bytes })?;
            self.basis.resize_with(basis_len, Polynomial::zero);
        }

        ensure_vec_len(
            &mut self.row_shifted_deg,
            num_rows,
            0,
            "koetter row shifted degrees",
        )?;
        ensure_vec_len(
            &mut self.row_leading_col,
            num_rows,
            0,
            "koetter row leading columns",
        )?;
        ensure_vec_len(
            &mut self.deltas,
            num_rows,
            Elem::<F>::ZERO,
            "koetter discrepancies",
        )?;

        let stride_sq = checked_mul(max_multiplicity, max_multiplicity, "koetter local jet grid")?;
        let jets_len = checked_mul(num_rows, stride_sq, "koetter local jets")?;
        ensure_vec_len(
            &mut self.jets,
            jets_len,
            Elem::<F>::ZERO,
            "koetter local jets",
        )?;
        ensure_vec_len(
            &mut self.x_jet,
            max_multiplicity,
            Elem::<F>::ZERO,
            "koetter univariate jet",
        )?;

        self.init_basis(num_rows, y_weight, constraints)?;
        self.rows = num_rows;
        self.stride = max_multiplicity;
        Ok(())
    }

    fn init_basis(
        &mut self,
        num_rows: usize,
        y_weight: usize,
        constraints: usize,
    ) -> Result<(), Error> {
        let max_poly_coeffs = checked_add(constraints, 1, "koetter polynomial degree")?;
        let temp_bytes = checked_mul(max_poly_coeffs, F::BYTES, "koetter temp polynomial")?;
        if self.temp_poly.retained_capacity_bytes() < temp_bytes {
            self.temp_poly.resize_coefficients(max_poly_coeffs)?;
        }
        self.temp_poly.set_zero();

        for j in 0..num_rows {
            let jw = j * y_weight;
            for c in 0..num_rows {
                let cw = c * y_weight;
                let cap_coeffs = if constraints == 0 {
                    usize::from(j == c)
                } else if cw <= jw || constraints >= cw - jw {
                    max_poly_coeffs
                } else {
                    0
                };
                let poly = &mut self.basis[j * num_rows + c];
                if cap_coeffs > 0 {
                    let req_bytes = checked_mul(cap_coeffs, F::BYTES, "koetter basis capacity")?;
                    if poly.retained_capacity_bytes() < req_bytes {
                        poly.resize_coefficients(cap_coeffs)?;
                    }
                }
                poly.set_zero();
                if j == c {
                    poly.set_coefficient(0, Elem::<F>::ONE)?;
                }
            }
            self.row_shifted_deg[j] = jw;
            self.row_leading_col[j] = j;
        }
        Ok(())
    }

    fn init_point_jets(&mut self, x: Elem<F>, y: Elem<F>, multiplicity: usize) {
        let num_rows = self.rows;
        let stride = self.stride;
        let row_jet_span = stride * stride;
        for j in 0..num_rows {
            let jet_base = j * row_jet_span;
            for u in 0..multiplicity {
                let start = jet_base + u * stride;
                self.jets[start..start + (multiplicity - u)].fill(Elem::<F>::ZERO);
            }
            let basis_base = j * num_rows;
            let mut started = false;
            for b in (0..num_rows).rev() {
                let poly = &self.basis[basis_base + b];
                if !started && poly.is_zero() {
                    continue;
                }
                if started {
                    for u in 0..multiplicity {
                        let start = jet_base + u * stride;
                        let len = multiplicity - u;
                        let row = &mut self.jets[start..start + len];
                        for v in (1..len).rev() {
                            row[v] = row[v].mul(y).add(row[v - 1]);
                        }
                        row[0] = row[0].mul(y);
                    }
                }
                if !poly.is_zero() {
                    eval_univariate_hasse_jet(poly, x, &mut self.x_jet[..multiplicity]);
                    for u in 0..multiplicity {
                        let idx = jet_base + u * stride;
                        self.jets[idx] = self.jets[idx].add(self.x_jet[u]);
                    }
                    started = true;
                }
            }
        }
    }

    fn eliminate_non_pivot(
        &mut self,
        pivot: usize,
        inv_delta_p: Elem<F>,
        total: usize,
        u: usize,
        multiplicity: usize,
    ) -> Result<(), Error> {
        let num_rows = self.rows;
        let stride = self.stride;
        let row_jet_span = stride * stride;
        for j in 0..num_rows {
            if j == pivot {
                continue;
            }
            let delta_j = self.deltas[j];
            if delta_j.is_zero() {
                continue;
            }
            let ratio = delta_j.mul(inv_delta_p);
            let neg_ratio = ratio.neg();

            let (row_j, row_p) = if j < pivot {
                let (left, right) = self.basis.split_at_mut(pivot * num_rows);
                (
                    &mut left[j * num_rows..(j + 1) * num_rows],
                    &right[..num_rows],
                )
            } else {
                let (left, right) = self.basis.split_at_mut(j * num_rows);
                (
                    &mut right[..num_rows],
                    &left[pivot * num_rows..(pivot + 1) * num_rows],
                )
            };
            for (dst, src) in row_j.iter_mut().zip(row_p.iter()) {
                if !src.is_zero() {
                    dst.add_scaled_assign(neg_ratio, src)?;
                }
            }

            let j_base = j * row_jet_span;
            let p_base = pivot * row_jet_span;
            self.jets[j_base + u * stride + (total - u)] = Elem::<F>::ZERO;
            for s_prime in total..multiplicity {
                let u_start = if s_prime == total { u + 1 } else { 0 };
                for u_prime in u_start..=s_prime {
                    let v_prime = s_prime - u_prime;
                    let p_val = self.jets[p_base + u_prime * stride + v_prime];
                    if !p_val.is_zero() {
                        let j_idx = j_base + u_prime * stride + v_prime;
                        self.jets[j_idx] = self.jets[j_idx].sub(ratio.mul(p_val));
                    }
                }
            }
        }
        Ok(())
    }

    fn advance_pivot(
        &mut self,
        pivot: usize,
        neg_x: Elem<F>,
        multiplicity: usize,
    ) -> Result<(), Error> {
        let num_rows = self.rows;
        let p_base = pivot * num_rows;
        for c in 0..num_rows {
            let poly = &mut self.basis[p_base + c];
            if !poly.is_zero() {
                self.temp_poly.set_zero();
                self.temp_poly
                    .add_scaled_shifted_assign(Elem::<F>::ONE, poly, 1)?;
                self.temp_poly.add_scaled_assign(neg_x, poly)?;
                core::mem::swap(poly, &mut self.temp_poly);
            }
        }
        self.row_shifted_deg[pivot] += 1;

        let stride = self.stride;
        let jet_base = pivot * stride * stride;
        for u_prime in (1..multiplicity).rev() {
            let len = multiplicity - u_prime;
            let dst_start = jet_base + u_prime * stride;
            let src_start = jet_base + (u_prime - 1) * stride;
            let (left, right) = self.jets.split_at_mut(dst_start);
            right[..len].copy_from_slice(&left[src_start..src_start + len]);
        }
        self.jets[jet_base..jet_base + multiplicity].fill(Elem::<F>::ZERO);
        Ok(())
    }

    fn impose_point(&mut self, x: Elem<F>, y: Elem<F>, multiplicity: usize) -> Result<(), Error> {
        if multiplicity == 0 {
            return Ok(());
        }
        self.init_point_jets(x, y, multiplicity);

        let num_rows = self.rows;
        let stride = self.stride;
        let row_jet_span = stride * stride;
        let neg_x = x.neg();

        for total in 0..multiplicity {
            for u in 0..=total {
                let v = total - u;
                let mut pivot: Option<usize> = None;
                for j in 0..num_rows {
                    let delta = self.jets[j * row_jet_span + u * stride + v];
                    self.deltas[j] = delta;
                    if !delta.is_zero() {
                        let better = match pivot {
                            None => true,
                            Some(p) => {
                                (self.row_shifted_deg[j], self.row_leading_col[j])
                                    < (self.row_shifted_deg[p], self.row_leading_col[p])
                            }
                        };
                        if better {
                            pivot = Some(j);
                        }
                    }
                }
                let Some(p) = pivot else {
                    continue;
                };
                let inv_delta_p = self.deltas[p].inv();
                self.eliminate_non_pivot(p, inv_delta_p, total, u, multiplicity)?;
                self.advance_pivot(p, neg_x, multiplicity)?;
            }
        }
        Ok(())
    }

    fn finish_into(
        &self,
        bounds: InterpolationBounds,
        constraints: usize,
        output_rows: &mut Vec<Polynomial<F>>,
    ) -> Result<usize, Error> {
        let num_rows = self.rows;
        let mut best = 0usize;
        for j in 1..num_rows {
            if (self.row_shifted_deg[j], self.row_leading_col[j])
                < (self.row_shifted_deg[best], self.row_leading_col[best])
            {
                best = j;
            }
        }
        let best_deg = self.row_shifted_deg[best];
        if best_deg > bounds.weighted_degree() {
            return Err(Error::InsufficientInterpolationSpace {
                monomials: bounds.monomials(),
                constraints,
            });
        }

        let best_base = best * num_rows;
        let best_slice = &self.basis[best_base..best_base + num_rows];
        let trimmed_len = best_slice
            .iter()
            .rposition(|poly| !poly.is_zero())
            .map_or(0, |last| last + 1);
        debug_assert!(trimmed_len > 0, "selected Kötter basis row must be nonzero");

        if output_rows.len() < trimmed_len {
            let extra = trimmed_len - output_rows.len();
            let bytes = checked_mul(
                extra,
                core::mem::size_of::<Polynomial<F>>(),
                "koetter output rows",
            )?;
            output_rows
                .try_reserve_exact(extra)
                .map_err(|_| Error::ReserveFailed { bytes })?;
            output_rows.resize_with(trimmed_len, Polynomial::zero);
        }
        for (dst, src) in output_rows[..trimmed_len]
            .iter_mut()
            .zip(&best_slice[..trimmed_len])
        {
            if src.is_zero() {
                dst.set_zero();
            } else {
                dst.assign_packed(src.as_packed())?;
            }
        }
        output_rows.truncate(trimmed_len);
        Ok(best_deg)
    }
}

fn eval_univariate_hasse_jet<F: FieldBuffer>(
    poly: &Polynomial<F>,
    x: Elem<F>,
    out: &mut [Elem<F>],
) {
    let m = out.len();
    out.fill(Elem::<F>::ZERO);
    if m == 0 || poly.is_zero() {
        return;
    }
    for (step, coeff) in poly.coefficients().rev().enumerate() {
        let max_u = (m - 1).min(step);
        for u in (1..=max_u).rev() {
            out[u] = out[u].mul(x).add(out[u - 1]);
        }
        out[0] = out[0].mul(x).add(coeff);
    }
}

fn ensure_vec_len<T: Copy>(
    buf: &mut Vec<T>,
    required: usize,
    fill: T,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.len() < required {
        let extra = required - buf.len();
        let bytes = checked_mul(required, core::mem::size_of::<T>(), resource)?;
        buf.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
        buf.resize(required, fill);
    }
    Ok(())
}

/// Interpolate a minimal `(1, y_weight)`-weighted-degree bivariate polynomial satisfying `matrix`.
///
/// Writes trimmed `Y`-coefficient rows into `output_rows` and returns the weighted degree.
/// Leaves `output_rows` unchanged on error.
#[allow(dead_code)]
#[track_caller]
pub(crate) fn interpolate_koetter_into<F: FieldBuffer>(
    points: &[Elem<F>],
    matrix: MatrixView<'_, F>,
    bounds: InterpolationBounds,
    scratch: &mut KoetterScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    assert_eq!(
        points.len(),
        matrix.rows(),
        "interpolate_koetter_into: points length {} does not match matrix rows {}",
        points.len(),
        matrix.rows()
    );
    let constraints = matrix.cost();
    let max_m = matrix
        .entries()
        .iter()
        .map(|entry| entry.multiplicity)
        .max()
        .unwrap_or(0);
    scratch.prepare(bounds, constraints, max_m)?;

    for (coord, &x) in points.iter().enumerate() {
        let Some(entries) = matrix.row(coord) else {
            continue;
        };
        for entry in entries {
            scratch.impose_point(x, entry.symbol, entry.multiplicity)?;
        }
    }

    let best_deg = scratch.finish_into(bounds, constraints, output_rows)?;
    debug_assert!(
        verify_hasse_rows(output_rows, points, matrix)
            .expect("verified points and matrix geometry")
    );
    debug_assert_eq!(
        actual_weighted_degree(output_rows, bounds.y_weight()),
        Some(best_deg)
    );
    Ok(best_deg)
}

/// Interpolate a minimal `(1, y_weight)`-weighted-degree polynomial for uniform multiplicity.
///
/// Avoids allocating a [`crate::interpolation::MultiplicityMatrix`] and writes trimmed
/// `Y`-coefficient rows into `output_rows`. Leaves `output_rows` unchanged on error.
#[allow(dead_code)]
#[track_caller]
pub(crate) fn interpolate_koetter_uniform_into<F: FieldBuffer>(
    points: &[Elem<F>],
    values: &[Elem<F>],
    multiplicity: usize,
    bounds: InterpolationBounds,
    scratch: &mut KoetterScratch<F>,
    output_rows: &mut Vec<Polynomial<F>>,
) -> Result<usize, Error> {
    assert_eq!(
        points.len(),
        values.len(),
        "interpolate_koetter_uniform_into: points length {} does not match values length {}",
        points.len(),
        values.len()
    );
    let per_point = checked_triangular(multiplicity, "koetter uniform constraint cost")?;
    let constraints = checked_mul(points.len(), per_point, "koetter uniform constraint cost")?;
    let max_m = if points.is_empty() { 0 } else { multiplicity };
    scratch.prepare(bounds, constraints, max_m)?;

    if multiplicity > 0 {
        for (&x, &y) in points.iter().zip(values.iter()) {
            scratch.impose_point(x, y, multiplicity)?;
        }
    }

    let best_deg = scratch.finish_into(bounds, constraints, output_rows)?;
    debug_assert!(
        verify_hasse_uniform(output_rows, points, values, multiplicity)
            .expect("verified points and values geometry")
    );
    debug_assert_eq!(
        actual_weighted_degree(output_rows, bounds.y_weight()),
        Some(best_deg)
    );
    Ok(best_deg)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
    use poly_ring::poly::Polynomial;

    use super::{KoetterScratch, interpolate_koetter_into, interpolate_koetter_uniform_into};
    use crate::error::Error;
    use crate::interpolation::verify::{
        actual_weighted_degree, actual_y_degree, verify_hasse_rows, verify_hasse_uniform,
    };
    use crate::interpolation::{MatrixView, Multiplicity};
    use crate::params::InterpolationBounds;

    type Gf256 = FiniteField<2, 8, BinaryPoly<{ AES }>>;
    type Gf5 = FiniteField<5, 1>;

    fn gf256(value: u8) -> Elem<Gf256> {
        Elem::<Gf256>::from_raw(value)
    }

    fn m31(value: u32) -> Elem<Mersenne31> {
        Elem::<Mersenne31>::from_raw(value)
    }

    fn gf5(value: u64) -> Elem<Gf5> {
        Elem::<Gf5>::from_raw(value)
    }

    fn eval_bivariate<F: FieldBuffer>(
        rows: &[Polynomial<F>],
        message: &Polynomial<F>,
    ) -> Polynomial<F> {
        let mut acc = Polynomial::<F>::zero();
        for row in rows.iter().rev() {
            let mut next = acc.multiply(message).unwrap();
            next.add_assign(row).unwrap();
            acc = next;
        }
        acc
    }

    #[test]
    fn gf256_uniform_and_nonuniform_multi_symbol_points() {
        let points: Vec<Elem<Gf256>> = (1..=12).map(gf256).collect();
        let message = Polynomial::<Gf256>::from_coefficients(&[
            gf256(0x12),
            gf256(0x34),
            gf256(0x56),
            gf256(0x78),
        ])
        .unwrap();
        let mut values: Vec<Elem<Gf256>> = points.iter().map(|&x| message.evaluate(x)).collect();
        // Inject 2 errors so GS (s=2, l=3, D=17) still recovers message as a root.
        values[2] = values[2].add(gf256(0x99));
        values[9] = values[9].add(gf256(0x42));

        let bounds = InterpolationBounds::new(3, 3, 17);
        let mut scratch = KoetterScratch::new();
        let mut rows = Vec::new();
        let wdeg =
            interpolate_koetter_uniform_into(&points, &values, 2, bounds, &mut scratch, &mut rows)
                .unwrap();
        assert!(wdeg <= bounds.weighted_degree());
        assert_eq!(actual_weighted_degree(&rows, 3), Some(wdeg));
        assert!(verify_hasse_uniform(&rows, &points, &values, 2).unwrap());
        assert!(eval_bivariate(&rows, &message).is_zero());

        // Nonuniform matrix with multiple distinct (y, m) pairs at the same coordinate!
        let mut entries = Vec::new();
        let mut offsets = vec![0];
        let mut cost = 0usize;
        let mut sum = 0usize;
        for (idx, &val) in values.iter().enumerate() {
            if idx == 2 || idx == 9 {
                let alt = message.evaluate(points[idx]);
                let mut pair = [
                    Multiplicity {
                        symbol: val,
                        multiplicity: 1,
                    },
                    Multiplicity {
                        symbol: alt,
                        multiplicity: 2,
                    },
                ];
                if pair[0].symbol.to_index() > pair[1].symbol.to_index() {
                    pair.swap(0, 1);
                }
                entries.extend_from_slice(&pair);
                cost += 1 + 3;
                sum += 3;
            } else {
                entries.push(Multiplicity {
                    symbol: val,
                    multiplicity: 2,
                });
                cost += 3;
                sum += 2;
            }
            offsets.push(entries.len());
        }
        let matrix = MatrixView::new_validated(&offsets, &entries, cost, sum);
        // C = 10 * 3 + 2 * 4 = 38; A(17, 3, w=3) = 4*18 - 3*6 = 54 > 38.
        let mut nonuniform_rows = Vec::new();
        let nu_wdeg =
            interpolate_koetter_into(&points, matrix, bounds, &mut scratch, &mut nonuniform_rows)
                .unwrap();
        assert!(nu_wdeg <= bounds.weighted_degree());
        assert!(verify_hasse_rows(&nonuniform_rows, &points, matrix).unwrap());
        assert!(eval_bivariate(&nonuniform_rows, &message).is_zero());
    }

    #[test]
    fn mersenne31_and_small_prime_high_multiplicity_exact() {
        // Mersenne31 with m = 3 and m = 5.
        let points_m31: Vec<Elem<Mersenne31>> = (1..=7).map(m31).collect();
        let msg_m31 =
            Polynomial::<Mersenne31>::from_coefficients(&[m31(5), m31(11), m31(17)]).unwrap();
        let mut vals_m31: Vec<Elem<Mersenne31>> =
            points_m31.iter().map(|&x| msg_m31.evaluate(x)).collect();
        vals_m31[0] = m31(999);

        let mut scratch_m31 = KoetterScratch::new();
        let mut rows_m31 = Vec::new();
        // m = 3: C = 7 * 6 = 42. w = 2, l = 4, D = 15 -> A = 5*16 - 2*10 = 60 > 42.
        let bounds3 = InterpolationBounds::new(2, 4, 15);
        let wdeg3 = interpolate_koetter_uniform_into(
            &points_m31,
            &vals_m31,
            3,
            bounds3,
            &mut scratch_m31,
            &mut rows_m31,
        )
        .unwrap();
        assert!(wdeg3 <= 15);
        assert!(verify_hasse_uniform(&rows_m31, &points_m31, &vals_m31, 3).unwrap());
        assert!(eval_bivariate(&rows_m31, &msg_m31).is_zero());

        // m = 5: C = 7 * 15 = 105. w = 2, l = 6, D = 25 -> A = 7*26 - 2*21 = 140 > 105.
        let bounds5 = InterpolationBounds::new(2, 6, 25);
        let wdeg5 = interpolate_koetter_uniform_into(
            &points_m31,
            &vals_m31,
            5,
            bounds5,
            &mut scratch_m31,
            &mut rows_m31,
        )
        .unwrap();
        assert!(wdeg5 <= 25);
        assert!(verify_hasse_uniform(&rows_m31, &points_m31, &vals_m31, 5).unwrap());
        assert!(eval_bivariate(&rows_m31, &msg_m31).is_zero());

        // GF(5) with m = 5 (multiplicity == characteristic!) exercising Lucas binomials.
        let points_gf5: Vec<Elem<Gf5>> = (0..5).map(gf5).collect();
        let msg_gf5 = Polynomial::<Gf5>::from_coefficients(&[gf5(2), gf5(4)]).unwrap();
        let vals_gf5: Vec<Elem<Gf5>> = points_gf5.iter().map(|&x| msg_gf5.evaluate(x)).collect();
        let mut scratch_gf5 = KoetterScratch::new();
        let mut rows_gf5 = Vec::new();
        // C = 5 * 15 = 75. w = 1, l = 8, D = 14 -> A = 9*15 - 1*36 = 99 > 75.
        let bounds_gf5 = InterpolationBounds::new(1, 8, 14);
        let wdeg_gf5 = interpolate_koetter_uniform_into(
            &points_gf5,
            &vals_gf5,
            5,
            bounds_gf5,
            &mut scratch_gf5,
            &mut rows_gf5,
        )
        .unwrap();
        assert!(wdeg_gf5 <= 14);
        assert!(verify_hasse_uniform(&rows_gf5, &points_gf5, &vals_gf5, 5).unwrap());
        assert!(eval_bivariate(&rows_gf5, &msg_gf5).is_zero());
    }

    #[test]
    fn y_weight_zero_and_empty_constraints() {
        // y_weight = 0 (k = 1) with multiplicity 2.
        let points = [m31(1), m31(2), m31(3), m31(4), m31(5)];
        let values = [m31(7), m31(7), m31(7), m31(99), m31(7)];
        let bounds = InterpolationBounds::new(0, 3, 4);
        let mut scratch = KoetterScratch::new();
        let mut rows = Vec::new();
        let wdeg =
            interpolate_koetter_uniform_into(&points, &values, 2, bounds, &mut scratch, &mut rows)
                .unwrap();
        assert!(wdeg <= 4);
        assert!(verify_hasse_uniform(&rows, &points, &values, 2).unwrap());
        let constant_msg = Polynomial::<Mersenne31>::constant(m31(7)).unwrap();
        assert!(eval_bivariate(&rows, &constant_msg).is_zero());

        // C = 0 (empty matrix and multiplicity = 0).
        let offsets = [0; 6];
        let empty_matrix = MatrixView::new_validated(&offsets, &[], 0, 0);
        let zero_bounds = InterpolationBounds::new(3, 2, 5);
        let deg_empty =
            interpolate_koetter_into(&points, empty_matrix, zero_bounds, &mut scratch, &mut rows)
                .unwrap();
        assert_eq!(deg_empty, 0);
        assert_eq!(rows, vec![Polynomial::one().unwrap()]);
        assert_eq!(actual_y_degree(&rows), Some(0));

        let deg_m0 = interpolate_koetter_uniform_into(
            &points,
            &values,
            0,
            zero_bounds,
            &mut scratch,
            &mut rows,
        )
        .unwrap();
        assert_eq!(deg_m0, 0);
        assert_eq!(rows, vec![Polynomial::one().unwrap()]);
    }

    #[test]
    fn scratch_reuse_matches_fresh_and_errors_preserve_output() {
        let points: Vec<Elem<Gf256>> = (1..=8).map(gf256).collect();
        let bounds_a = InterpolationBounds::new(2, 3, 12);
        let vals_a: Vec<Elem<Gf256>> = (0..8u8).map(|i| gf256(i * 7 + 3)).collect();

        let bounds_b = InterpolationBounds::new(1, 2, 10);
        let vals_b: Vec<Elem<Gf256>> = (0..8u8).map(|i| gf256(i * 11 + 5)).collect();

        let mut reused = KoetterScratch::new();
        let mut out_a1 = Vec::new();
        let deg_a1 = interpolate_koetter_uniform_into(
            &points,
            &vals_a,
            2,
            bounds_a,
            &mut reused,
            &mut out_a1,
        )
        .unwrap();

        let mut out_b = Vec::new();
        let deg_b = interpolate_koetter_uniform_into(
            &points,
            &vals_b,
            2,
            bounds_b,
            &mut reused,
            &mut out_b,
        )
        .unwrap();

        // Run A again into the SAME out_b buffer and reused scratch.
        let mut out_a2 = out_b.clone();
        let deg_a2 = interpolate_koetter_uniform_into(
            &points,
            &vals_a,
            2,
            bounds_a,
            &mut reused,
            &mut out_a2,
        )
        .unwrap();

        let mut fresh = KoetterScratch::new();
        let mut fresh_b = Vec::new();
        let fresh_deg_b = interpolate_koetter_uniform_into(
            &points,
            &vals_b,
            2,
            bounds_b,
            &mut fresh,
            &mut fresh_b,
        )
        .unwrap();

        assert_eq!(deg_a1, deg_a2);
        assert_eq!(out_a1, out_a2);
        assert_eq!(deg_b, fresh_deg_b);
        assert_eq!(out_b, fresh_b);

        // Insufficient space leaves output_rows untouched.
        let tiny_bounds = InterpolationBounds::new(2, 1, 3);
        let saved = out_a2.clone();
        let err = interpolate_koetter_uniform_into(
            &points,
            &vals_a,
            2,
            tiny_bounds,
            &mut reused,
            &mut out_a2,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InsufficientInterpolationSpace { .. }));
        assert_eq!(out_a2, saved);

        // Verify steady-state reuse retains capacities across changed frames of identical bounds.
        let vals_a_alt: Vec<Elem<Gf256>> = (0..8u8).map(|i| gf256(i * 19 + 1)).collect();
        let cap_before: Vec<usize> = reused
            .basis
            .iter()
            .map(Polynomial::retained_capacity_bytes)
            .collect();
        let temp_before = reused.temp_poly.retained_capacity_bytes();
        interpolate_koetter_uniform_into(
            &points,
            &vals_a_alt,
            2,
            bounds_a,
            &mut reused,
            &mut out_a2,
        )
        .unwrap();
        let cap_after: Vec<usize> = reused
            .basis
            .iter()
            .map(Polynomial::retained_capacity_bytes)
            .collect();
        assert_eq!(cap_before, cap_after);
        assert_eq!(reused.temp_poly.retained_capacity_bytes(), temp_before);
    }

    #[test]
    fn edge_cases_zero_points_empty_rows_large_weight_and_overflow() {
        let mut scratch = KoetterScratch::<Mersenne31>::default();
        let mut rows = Vec::new();

        // Empty points slice for both uniform and matrix forms.
        let bounds = InterpolationBounds::new(3, 2, 5);
        assert_eq!(
            interpolate_koetter_uniform_into(&[], &[], 3, bounds, &mut scratch, &mut rows).unwrap(),
            0
        );
        assert_eq!(rows, vec![Polynomial::one().unwrap()]);

        let empty_mat = MatrixView::<Mersenne31>::new_validated(&[0], &[], 0, 0);
        assert_eq!(
            interpolate_koetter_into(&[], empty_mat, bounds, &mut scratch, &mut rows).unwrap(),
            0
        );

        // Large y_weight where y_degree * y_weight would overflow usize without clamping.
        let huge_weight_bounds = InterpolationBounds::new(usize::MAX, 4, 4);
        let pts_small = [m31(0), m31(1), m31(2), m31(3)];
        let vals_small = [m31(5), m31(6), m31(7), m31(8)];
        let deg_huge = interpolate_koetter_uniform_into(
            &pts_small,
            &vals_small,
            1,
            huge_weight_bounds,
            &mut scratch,
            &mut rows,
        )
        .unwrap();
        assert_eq!(deg_huge, 4);
        assert_eq!(actual_y_degree(&rows), Some(0));
        assert!(verify_hasse_uniform(&rows, &pts_small, &vals_small, 1).unwrap());

        // Nonuniform matrix with empty rows, x = 0, y = 0, and 3 symbols at one point.
        let pts_nu = [m31(0), m31(1), m31(2), m31(3), m31(4)];
        let entries_nu = [
            Multiplicity {
                symbol: m31(0),
                multiplicity: 3,
            },
            Multiplicity {
                symbol: m31(5),
                multiplicity: 2,
            },
            Multiplicity {
                symbol: m31(9),
                multiplicity: 1,
            },
            Multiplicity {
                symbol: m31(0),
                multiplicity: 2,
            },
            Multiplicity {
                symbol: m31(4),
                multiplicity: 2,
            },
        ];
        // Row 0: 3 entries (cost 6+3+1=10), Row 1: empty, Row 2: 1 entry (cost 3), Row 3: empty, Row 4: 1 entry (cost 3).
        let offsets_nu = [0, 3, 3, 4, 4, 5];
        let mat_nu = MatrixView::new_validated(&offsets_nu, &entries_nu, 16, 10);
        // w = 2, l = 4, D = 10 -> A(10, 4, 2) = 5*11 - 2*10 = 35 > 16.
        let bounds_nu = InterpolationBounds::new(2, 4, 10);
        let deg_nu =
            interpolate_koetter_into(&pts_nu, mat_nu, bounds_nu, &mut scratch, &mut rows).unwrap();
        assert!(deg_nu <= 10);
        assert!(verify_hasse_rows(&rows, &pts_nu, mat_nu).unwrap());
        assert_eq!(actual_y_degree(&rows), Some(rows.len() - 1));

        // GF(2^8) with multiplicity 4 (crosses binary power-of-two binomial threshold).
        let mut scratch_gf = KoetterScratch::<Gf256>::new();
        let mut rows_gf = Vec::new();
        let pts_gf = [gf256(0), gf256(1), gf256(2)];
        let msg_gf = Polynomial::<Gf256>::from_coefficients(&[gf256(7), gf256(3)]).unwrap();
        let vals_gf: Vec<_> = pts_gf.iter().map(|&x| msg_gf.evaluate(x)).collect();
        // C = 3 * 10 = 30. w = 1, l = 6, D = 10 -> A(10, 6, 1) = 7*11 - 21 = 56 > 30.
        let bounds_gf = InterpolationBounds::new(1, 6, 10);
        let deg_gf = interpolate_koetter_uniform_into(
            &pts_gf,
            &vals_gf,
            4,
            bounds_gf,
            &mut scratch_gf,
            &mut rows_gf,
        )
        .unwrap();
        assert!(deg_gf <= 10);
        assert!(verify_hasse_uniform(&rows_gf, &pts_gf, &vals_gf, 4).unwrap());
        assert!(eval_bivariate(&rows_gf, &msg_gf).is_zero());

        // Geometry overflow on huge multiplicity.
        let err = interpolate_koetter_uniform_into(
            &pts_small,
            &vals_small,
            usize::MAX,
            bounds,
            &mut scratch,
            &mut rows,
        )
        .unwrap_err();
        assert!(matches!(err, Error::GeometryOverflow { .. }));
    }
}
