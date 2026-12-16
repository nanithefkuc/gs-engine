//! Water-filling layer decomposition (`h_{i,j}`) for general KV interpolation modules.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::eval::{NewtonScratch, interpolate_newton_scratch};
use poly_ring::poly::Polynomial;

use crate::domain::{GeometryScratch, PreparedGeometry};
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul};
use crate::interpolation::{MatrixView, Multiplicity};

/// Reusable water-filling layer decomposition and diagonal-divisor builder.
///
/// Decomposes a canonical CSR [`MatrixView`] of coordinate `(symbol, multiplicity)`
/// pairs into `l = y_degree` water-filling layers `R_1(X), ..., R_l(X)` and
/// remaining multiplicity dividers `G_0(X), ..., G_l(X)` such that
/// `B_j(X, Y) = G_j(X) * prod_{u=1}^j (Y - R_u(X))` spans all Hasse-constrained
/// polynomials of `Y`-degree at most `l` over `F[X]`.
#[derive(Debug)]
pub(crate) struct LayerPlan<F: FieldBuffer> {
    rem: Vec<usize>,
    layer_points: Vec<Elem<F>>,
    layer_values: Vec<Elem<F>>,
    cur_entry_indices: Vec<usize>,
    prev_entry_indices: Vec<usize>,
    h_profile: Vec<usize>,
    r_polys: Vec<Polynomial<F>>,
    g_polys: Vec<Polynomial<F>>,
    cur_g: Polynomial<F>,
    temp_g: Polynomial<F>,
    newton_scratch: NewtonScratch<F>,
    newton_capacity: usize,
    code_length: usize,
    y_degree: usize,
}

impl<F: FieldBuffer> Default for LayerPlan<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: FieldBuffer> LayerPlan<F> {
    /// Construct an empty layer decomposition workspace.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            rem: Vec::new(),
            layer_points: Vec::new(),
            layer_values: Vec::new(),
            cur_entry_indices: Vec::new(),
            prev_entry_indices: Vec::new(),
            h_profile: Vec::new(),
            r_polys: Vec::new(),
            g_polys: Vec::new(),
            cur_g: Polynomial::zero(),
            temp_g: Polynomial::zero(),
            newton_scratch: NewtonScratch::default(),
            newton_capacity: 0,
            code_length: 0,
            y_degree: 0,
        }
    }

    /// Decompose `matrix` over `geometry` up to `y_degree` layers, retaining
    /// internal heap capacities across calls.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] if layout
    /// arithmetic overflows or heap reservation fails.
    ///
    /// # Panics
    ///
    /// Panics if `matrix.rows() != geometry.len()` or `geometry.len() == 0`.
    #[track_caller]
    pub(crate) fn decompose(
        &mut self,
        geometry: &PreparedGeometry<F>,
        geom_scratch: &mut GeometryScratch<F>,
        matrix: MatrixView<'_, F>,
        y_degree: usize,
    ) -> Result<(), Error> {
        let n = geometry.len();
        assert_eq!(
            matrix.rows(),
            n,
            "LayerPlan::decompose: matrix rows {} do not match domain length {n}",
            matrix.rows()
        );
        assert!(
            n > 0,
            "LayerPlan::decompose: evaluation domain must be non-empty"
        );

        let l_plus_1 = checked_add(y_degree, 1, "layer profile rows")?;
        let profile_len = checked_mul(n, l_plus_1, "layer profile entries")?;

        self.prepare_buffers(n, y_degree, l_plus_1, profile_len, matrix)?;
        self.init_zero_profile(n, l_plus_1, matrix);
        self.build_layers(geometry, geom_scratch, matrix, n, y_degree, l_plus_1)?;
        self.build_g_polys(geometry, n, y_degree, l_plus_1)?;
        Ok(())
    }

    /// Interpolant `R_u(X)` for zero-based layer `layer_index` (`0 <= layer_index < y_degree`).
    #[must_use]
    pub(crate) fn r_poly(&self, layer_index: usize) -> &Polynomial<F> {
        debug_assert!(layer_index < self.y_degree);
        &self.r_polys[layer_index]
    }

    /// Univariate leading factor `G_j(X)` for `0 <= j <= y_degree`.
    #[must_use]
    pub(crate) fn g_poly(&self, row: usize) -> &Polynomial<F> {
        debug_assert!(row <= self.y_degree);
        &self.g_polys[row]
    }

    /// Remaining maximum multiplicity `h_{i,j}` at `coordinate` after `row` layers.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn h_value(&self, coordinate: usize, row: usize) -> usize {
        debug_assert!(coordinate < self.code_length && row <= self.y_degree);
        let l_plus_1 = self.y_degree + 1;
        self.h_profile[coordinate * l_plus_1 + row]
    }

    fn prepare_buffers(
        &mut self,
        n: usize,
        y_degree: usize,
        l_plus_1: usize,
        profile_len: usize,
        matrix: MatrixView<'_, F>,
    ) -> Result<(), Error> {
        let entries = matrix.entries();
        self.rem.clear();
        reserve_vec_capacity(&mut self.rem, entries.len(), "layer multiplicity residuals")?;
        for entry in entries {
            self.rem.push(entry.multiplicity);
        }

        reserve_vec_capacity(&mut self.layer_points, n, "layer support points")?;
        reserve_vec_capacity(&mut self.layer_values, n, "layer support values")?;
        reserve_vec_capacity(&mut self.cur_entry_indices, n, "layer entry indices")?;
        reserve_vec_capacity(
            &mut self.prev_entry_indices,
            n,
            "previous layer entry indices",
        )?;
        reserve_vec_capacity(&mut self.h_profile, profile_len, "layer height profile")?;
        self.h_profile.resize(profile_len, 0);
        self.h_profile[..profile_len].fill(0);

        if self.r_polys.len() < y_degree {
            reserve_vec_capacity(&mut self.r_polys, y_degree, "layer interpolants")?;
            self.r_polys.resize_with(y_degree, Polynomial::zero);
        }
        let coeff_bytes = checked_mul(n, F::BYTES, "layer interpolant coefficients")?;
        for poly in &mut self.r_polys[..y_degree] {
            if poly.retained_capacity_bytes() < coeff_bytes {
                poly.resize_coefficients(n)?;
            }
            poly.set_zero();
        }

        if self.g_polys.len() < l_plus_1 {
            reserve_vec_capacity(&mut self.g_polys, l_plus_1, "layer vanishing divisors")?;
            self.g_polys.resize_with(l_plus_1, Polynomial::zero);
        }
        for poly in &mut self.g_polys[..l_plus_1] {
            poly.set_zero();
        }

        self.code_length = n;
        self.y_degree = y_degree;
        Ok(())
    }

    fn init_zero_profile(&mut self, n: usize, l_plus_1: usize, matrix: MatrixView<'_, F>) {
        let mut entry_offset = 0usize;
        for i in 0..n {
            let row_len = matrix.row(i).map_or(0, <[Multiplicity<F>]>::len);
            let mut max_rem = 0usize;
            for &r in &self.rem[entry_offset..entry_offset + row_len] {
                max_rem = max_rem.max(r);
            }
            self.h_profile[i * l_plus_1] = max_rem;
            entry_offset += row_len;
        }
    }

    fn build_layers(
        &mut self,
        geometry: &PreparedGeometry<F>,
        geom_scratch: &mut GeometryScratch<F>,
        matrix: MatrixView<'_, F>,
        n: usize,
        y_degree: usize,
        l_plus_1: usize,
    ) -> Result<(), Error> {
        let points = geometry.points();
        self.prev_entry_indices.clear();

        for u in 1..=y_degree {
            self.layer_points.clear();
            self.layer_values.clear();
            self.cur_entry_indices.clear();

            let mut entry_offset = 0usize;
            for (i, &x_i) in points.iter().enumerate() {
                let row = matrix.row(i).unwrap_or(&[]);
                let row_len = row.len();
                if row_len == 0 {
                    self.h_profile[i * l_plus_1 + u] = 0;
                    continue;
                }
                let rem_slice = &mut self.rem[entry_offset..entry_offset + row_len];
                // Select entry maximizing remaining multiplicity; CSR order breaks ties
                // by smallest canonical symbol index.
                let mut best_local = 0usize;
                let mut best_rem = 0usize;
                for (local_idx, &r) in rem_slice.iter().enumerate() {
                    if r > best_rem {
                        best_rem = r;
                        best_local = local_idx;
                    }
                }
                if best_rem > 0 {
                    rem_slice[best_local] -= 1;
                    self.layer_points.push(x_i);
                    self.layer_values.push(row[best_local].symbol);
                    self.cur_entry_indices.push(entry_offset + best_local);
                    let mut new_max = 0usize;
                    for &r in rem_slice.iter() {
                        new_max = new_max.max(r);
                    }
                    self.h_profile[i * l_plus_1 + u] = new_max;
                } else {
                    self.h_profile[i * l_plus_1 + u] = 0;
                }
                entry_offset += row_len;
            }

            if self.layer_points.is_empty() {
                // Remaining layers u..=y_degree are empty: r_polys and h_profile stay zero.
                break;
            }

            if u >= 2 && self.cur_entry_indices == self.prev_entry_indices {
                let (prev, rest) = self.r_polys.split_at_mut(u - 1);
                rest[0].assign_packed(prev[u - 2].as_packed())?;
            } else if self.layer_points.len() == n {
                geometry.interpolate_into(
                    &self.layer_values,
                    geom_scratch,
                    &mut self.r_polys[u - 1],
                )?;
            } else {
                if self.newton_capacity < n {
                    self.newton_scratch = NewtonScratch::new(n)?;
                    self.newton_capacity = n;
                }
                interpolate_newton_scratch(
                    &mut self.r_polys[u - 1],
                    &self.layer_points,
                    &self.layer_values,
                    &mut self.newton_scratch,
                )?;
            }

            core::mem::swap(&mut self.prev_entry_indices, &mut self.cur_entry_indices);
        }
        Ok(())
    }

    fn build_g_polys(
        &mut self,
        geometry: &PreparedGeometry<F>,
        n: usize,
        y_degree: usize,
        l_plus_1: usize,
    ) -> Result<(), Error> {
        let points = geometry.points();
        let vanishing = geometry.vanishing();

        let mut min_hl = usize::MAX;
        for i in 0..n {
            min_hl = min_hl.min(self.h_profile[i * l_plus_1 + y_degree]);
        }

        self.cur_g.set_zero();
        self.cur_g.set_coefficient(0, Elem::<F>::ONE)?;
        for _ in 0..min_hl {
            self.cur_g.multiply_into(vanishing, &mut self.temp_g)?;
            core::mem::swap(&mut self.cur_g, &mut self.temp_g);
        }
        for (i, &x_i) in points.iter().enumerate() {
            let rem_h = self.h_profile[i * l_plus_1 + y_degree] - min_hl;
            for _ in 0..rem_h {
                multiply_x_minus_into(&self.cur_g, x_i, &mut self.temp_g)?;
                core::mem::swap(&mut self.cur_g, &mut self.temp_g);
            }
        }
        self.g_polys[y_degree].assign_packed(self.cur_g.as_packed())?;

        for j in (0..y_degree).rev() {
            let mut all_one = true;
            let mut any_nonzero = false;
            for i in 0..n {
                let h_cur = self.h_profile[i * l_plus_1 + j];
                let h_next = self.h_profile[i * l_plus_1 + j + 1];
                debug_assert!(h_cur >= h_next);
                let delta = h_cur - h_next;
                debug_assert!(delta <= 1);
                if delta == 0 {
                    all_one = false;
                } else {
                    any_nonzero = true;
                }
            }

            if !any_nonzero {
                let (left, right) = self.g_polys.split_at_mut(j + 1);
                left[j].assign_packed(right[0].as_packed())?;
            } else if all_one {
                let (left, right) = self.g_polys.split_at_mut(j + 1);
                right[0].multiply_into(vanishing, &mut left[j])?;
            } else {
                self.cur_g.assign_packed(self.g_polys[j + 1].as_packed())?;
                for (i, &x_i) in points.iter().enumerate() {
                    let delta =
                        self.h_profile[i * l_plus_1 + j] - self.h_profile[i * l_plus_1 + j + 1];
                    for _ in 0..delta {
                        multiply_x_minus_into(&self.cur_g, x_i, &mut self.temp_g)?;
                        core::mem::swap(&mut self.cur_g, &mut self.temp_g);
                    }
                }
                self.g_polys[j].assign_packed(self.cur_g.as_packed())?;
            }
        }
        Ok(())
    }
}

fn reserve_vec_capacity<T>(
    buf: &mut Vec<T>,
    required_capacity: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.capacity() < required_capacity {
        let extra = required_capacity - buf.len();
        let bytes = checked_mul(required_capacity, core::mem::size_of::<T>(), resource)?;
        buf.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    Ok(())
}

fn multiply_x_minus_into<F: FieldBuffer>(
    poly: &Polynomial<F>,
    point: Elem<F>,
    out: &mut Polynomial<F>,
) -> Result<(), Error> {
    out.set_zero();
    if poly.is_zero() {
        return Ok(());
    }
    out.add_scaled_shifted_assign(Elem::<F>::ONE, poly, 1)?;
    if !point.is_zero() {
        out.add_scaled_assign(point.neg(), poly)?;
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

    use super::*;

    type Gf8B = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn gf8(raw: u8) -> Elem<Gf8B> {
        Gf8B::decode(&[raw])
    }

    fn m31(raw: u32) -> Elem<Mersenne31> {
        Elem::<Mersenne31>::from_raw(raw)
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

    fn closed_form_h<F: FieldBuffer>(row: &[Multiplicity<F>], j: usize) -> usize {
        let max_m = row.iter().map(|e| e.multiplicity).max().unwrap_or(0);
        for v in 0..=max_m {
            let l_v: usize = row.iter().map(|e| e.multiplicity.saturating_sub(v)).sum();
            if l_v <= j {
                return v;
            }
        }
        unreachable!("v = max_m always satisfies L_i(v) = 0 <= j");
    }

    fn assert_g_poly_exact<F: FieldBuffer>(
        points: &[Elem<F>],
        plan: &LayerPlan<F>,
        y_degree: usize,
    ) {
        for j in 0..=y_degree {
            let g = plan.g_poly(j);
            let mut expected_deg = 0usize;
            for (i, &x_i) in points.iter().enumerate() {
                let h = plan.h_value(i, j);
                expected_deg += h;
                for order in 0..h {
                    assert!(
                        g.evaluate_hasse(x_i, order).is_zero(),
                        "G_{j} failed root multiplicity {order} < {h} at coordinate {i}"
                    );
                }
                assert!(
                    !g.evaluate_hasse(x_i, h).is_zero(),
                    "G_{j} has excess multiplicity > {h} at coordinate {i}"
                );
            }
            assert_eq!(g.degree(), Some(expected_deg));
        }
    }

    #[test]
    fn water_filling_matches_closed_form_and_ties_canonical_gf8() {
        let domain = EvaluationDomain::<Gf8B>::additive_subspace(4).unwrap();
        let geometry = PreparedGeometry::from_binary_domain(domain).unwrap();
        let mut geom_scratch = GeometryScratch::new();
        let mut plan = LayerPlan::new();

        // Coord 0: two tied symbols (mult 2, 2); tie breaks by smaller to_index()!
        // Coord 1: empty (0 multiplicity)
        // Coord 2: tall tower (mult 5, mult 1)
        // Coord 3: single symbol (mult 1)
        let rows: [&[(Elem<Gf8B>, usize)]; 4] = [
            &[(gf8(9), 2), (gf8(3), 2)],
            &[],
            &[(gf8(7), 5), (gf8(1), 1)],
            &[(gf8(4), 1)],
        ];
        let (offsets, entries, cost, sum) = csr_buffers(&rows);
        let view = MatrixView::new_validated(&offsets, &entries, cost, sum);
        let l = 5usize;
        plan.decompose(&geometry, &mut geom_scratch, view, l)
            .unwrap();

        for i in 0..4 {
            let row = view.row(i).unwrap();
            for j in 0..=l {
                assert_eq!(plan.h_value(i, j), closed_form_h(row, j));
            }
        }
        assert_g_poly_exact(geometry.points(), &plan, l);

        // Verify layer interpolants at active coordinates and canonical tie-breaking at coord 0.
        let pts = geometry.points();
        // Layer 1 (u=1, index 0): coord 0 picks gf8(3), coord 2 picks gf8(7), coord 3 picks gf8(4)
        assert_eq!(plan.r_poly(0).evaluate(pts[0]), gf8(3));
        assert_eq!(plan.r_poly(0).evaluate(pts[2]), gf8(7));
        assert_eq!(plan.r_poly(0).evaluate(pts[3]), gf8(4));
        assert!(plan.r_poly(0).degree().is_none_or(|d| d < 3));
        // Layer 2 (u=2, index 1): coord 0 picks gf8(9), coord 2 picks gf8(7)
        assert_eq!(plan.r_poly(1).evaluate(pts[0]), gf8(9));
        assert_eq!(plan.r_poly(1).evaluate(pts[2]), gf8(7));
        // Layer 3 (u=3, index 2): coord 0 picks gf8(3), coord 2 picks gf8(7)
        assert_eq!(plan.r_poly(2).evaluate(pts[0]), gf8(3));
        assert_eq!(plan.r_poly(2).evaluate(pts[2]), gf8(7));
        // Layer 4 (u=4, index 3): coord 0 picks gf8(9), coord 2 picks gf8(7)
        assert_eq!(plan.r_poly(3).evaluate(pts[0]), gf8(9));
        assert_eq!(plan.r_poly(3).evaluate(pts[2]), gf8(7));
        // Layer 5 (u=5, index 4): only coord 2 has rem > 0, picks gf8(7) (or tied mult 1,1 -> gf8(1)!)
        // Wait: at u=5, coord 2 had rem=[1 (gf8(1)), 5-4=1 (gf8(7))] -> tie! Smallest index is gf8(1)!
        assert_eq!(plan.r_poly(4).evaluate(pts[2]), gf8(1));
        assert_eq!(plan.r_poly(4).degree(), Some(0));
    }

    #[test]
    fn water_filling_full_and_identical_layers_m31() {
        let points = vec![m31(2), m31(5), m31(9), m31(17), m31(31)];
        let domain = EvaluationDomain::<Mersenne31>::arbitrary(points.clone()).unwrap();
        let geometry = PreparedGeometry::from_domain(domain).unwrap();
        let mut geom_scratch = GeometryScratch::new();
        let mut plan = LayerPlan::new();

        // Uniform multiplicity s = 3, with l = 5 (> s)
        let r0 = [(m31(10), 3)];
        let r1 = [(m31(20), 3)];
        let r2 = [(m31(30), 3)];
        let r3 = [(m31(40), 3)];
        let r4 = [(m31(50), 3)];
        let (offsets, entries, cost, sum) = csr_buffers(&[&r0, &r1, &r2, &r3, &r4]);
        let view = MatrixView::new_validated(&offsets, &entries, cost, sum);

        plan.decompose(&geometry, &mut geom_scratch, view, 5)
            .unwrap();

        assert_g_poly_exact(&points, &plan, 5);
        assert_eq!(plan.r_poly(0), plan.r_poly(1));
        assert_eq!(plan.r_poly(1), plan.r_poly(2));
        assert!(plan.r_poly(3).is_zero());
        assert!(plan.r_poly(4).is_zero());
        for (i, &x_i) in points.iter().enumerate() {
            assert_eq!(
                plan.r_poly(0).evaluate(x_i),
                m31(u32::try_from((i + 1) * 10).unwrap())
            );
        }

        // Reuse same LayerPlan on empty matrix and y_degree = 0.
        let empty_rows: [&[(Elem<Mersenne31>, usize)]; 5] = [&[], &[], &[], &[], &[]];
        let (e_off, e_ent, e_cost, e_sum) = csr_buffers(&empty_rows);
        let empty_view = MatrixView::new_validated(&e_off, &e_ent, e_cost, e_sum);
        plan.decompose(&geometry, &mut geom_scratch, empty_view, 0)
            .unwrap();
        assert!(plan.g_poly(0).is_one());

        // Reuse on partial nonzero matrix with tall residue h_{i,l} > 1.
        let p0 = [(m31(7), 6)];
        let p1: [(Elem<Mersenne31>, usize); 0] = [];
        let p2 = [(m31(13), 4)];
        let p3 = [(m31(19), 5)];
        let p4 = [(m31(23), 4)];
        let (p_off, p_ent, p_cost, p_sum) = csr_buffers(&[&p0, &p1, &p2, &p3, &p4]);
        let p_view = MatrixView::new_validated(&p_off, &p_ent, p_cost, p_sum);
        plan.decompose(&geometry, &mut geom_scratch, p_view, 2)
            .unwrap();
        assert_g_poly_exact(&points, &plan, 2);
        assert_eq!(plan.h_value(0, 2), 4);
        assert_eq!(plan.h_value(1, 2), 0);
        assert_eq!(plan.h_value(2, 2), 2);
    }
}
