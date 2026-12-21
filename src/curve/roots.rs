//! Valuation-adapted global RR-coordinate root lifting at `P_0 = places[0]`
//! using a bounded incremental BFS double-frontier (`C5`).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};
use funcfield::params::Limits as FuncFieldLimits;
use funcfield::place::ExpansionWorkspace;
use gfm::dense::{Matrix, Ple};
use poly_ring::poly::{Polynomial, binomial};
use poly_ring::roots::{BinaryRootScratch, base_field_roots, binary_field_roots_into};

use crate::curve::filtration::{PreparedFiltration, alloc_zero_elems, to_i64, to_usize};
use crate::curve::geometry::Geometry;
use crate::curve::workspace::WorkspaceCore;
use crate::error::Error;
use crate::geometry::{checked_add, checked_mul};
use crate::params::Limits;

const SMALL_ODD_SCAN_MAX_ORDER: u128 = 1024;

pub(crate) trait CurveBaseRootDriver<F: FieldBuffer>: fmt::Debug + Send + Sync {
    fn clone_box(&self) -> Box<dyn CurveBaseRootDriver<F>>;
    fn find_roots_deg_ge_2(
        &self,
        poly: &Polynomial<F>,
        scratch: &mut BinaryRootScratch<F>,
        out: &mut Vec<Elem<F>>,
    ) -> Result<(), Error>;
}

#[derive(Clone, Copy, Debug)]
struct BinaryBaseRootDriver;

impl<F: BinaryField + FieldBuffer> CurveBaseRootDriver<F> for BinaryBaseRootDriver {
    fn clone_box(&self) -> Box<dyn CurveBaseRootDriver<F>> {
        Box::new(*self)
    }

    fn find_roots_deg_ge_2(
        &self,
        poly: &Polynomial<F>,
        scratch: &mut BinaryRootScratch<F>,
        out: &mut Vec<Elem<F>>,
    ) -> Result<(), Error> {
        let all = binary_field_roots_into(out, poly, scratch)?;
        debug_assert!(
            !all,
            "nonzero degree >= 2 polynomial cannot vanish identically"
        );
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct CurveRootConfig<F: FieldBuffer> {
    binary_driver: Option<Box<dyn CurveBaseRootDriver<F>>>,
}

impl<F: FieldBuffer> Clone for CurveRootConfig<F> {
    fn clone(&self) -> Self {
        Self {
            binary_driver: self.binary_driver.as_ref().map(|d| d.clone_box()),
        }
    }
}

impl<F: FieldBuffer> CurveRootConfig<F> {
    pub(crate) const fn generic() -> Self {
        Self {
            binary_driver: None,
        }
    }

    pub(crate) fn binary() -> Self
    where
        F: BinaryField,
    {
        Self {
            binary_driver: Some(Box::new(BinaryBaseRootDriver)),
        }
    }

    fn find_roots_deg_ge_2(
        &self,
        poly: &Polynomial<F>,
        scratch: &mut BinaryRootScratch<F>,
        out: &mut Vec<Elem<F>>,
    ) -> Result<(), Error> {
        out.clear();
        if let Some(driver) = self.binary_driver.as_deref() {
            return driver.find_roots_deg_ge_2(poly, scratch, out);
        }
        if F::ORDER <= SMALL_ODD_SCAN_MAX_ORDER {
            for idx in 0..F::ORDER {
                let x = Elem::<F>::from_index(idx).expect("idx < F::ORDER");
                if poly.evaluate(x).is_zero() {
                    out.push(x);
                }
            }
            return Ok(());
        }
        let found = base_field_roots(poly)?;
        if let Some(slice) = found.as_slice() {
            if out.capacity() < slice.len() {
                let extra = slice.len() - out.len();
                out.try_reserve_exact(extra)
                    .map_err(|_| Error::ReserveFailed {
                        bytes: slice.len().saturating_mul(core::mem::size_of::<Elem<F>>()),
                    })?;
            }
            out.extend_from_slice(slice);
        }
        Ok(())
    }
}

/// Valuation-adapted basis of `L(G)` at `P_0 = places[0]` and its change-of-basis
/// matrix back to canonical `RiemannRochSpace` coordinates.
#[derive(Clone, Debug)]
pub(crate) struct PreparedRootLifter<F: FieldBuffer> {
    dimension: usize,
    max_degree_bound: usize,
    /// Strictly increasing valuations `0 <= nu_0 < nu_1 < ... < nu_{k-1} <= deg(G)`.
    valuations: Vec<usize>,
    /// Monic basis jets `b_h(t_0) mod t_0^{b_max + 1}`, row-major `k x (b_max + 1)`.
    basis_jets: Vec<Elem<F>>,
    /// Coordinate transform `T` (`k x k`, row-major): `b_h = sum_m T[h, m] * canon[m]`.
    transform: Vec<Elem<F>>,
}

impl<F: FieldBuffer> PreparedRootLifter<F> {
    pub(crate) fn new(
        geometry: &Geometry<F>,
        max_degree_bound: usize,
        ff_limits: FuncFieldLimits,
    ) -> Result<Self, Error> {
        let prec_req = checked_add(max_degree_bound, 1, "curve root lifting precision")?;
        if prec_req > ff_limits.max_precision() {
            return Err(Error::ResourceLimit {
                resource: "precision",
                required: prec_req,
                limit: ff_limits.max_precision(),
            });
        }

        let space = geometry.space();
        let k = space.dimension();
        let param_0 = &geometry.parameters()[0];
        let jet_map = space
            .local_jet_map(param_0.clone(), ff_limits)
            .map_err(Error::from_funcfield)?;
        let inj_cutoff = to_usize(
            jet_map.injective_cutoff().max(0),
            "curve local jet injective cutoff",
        )?;
        let prec = prec_req.max(inj_cutoff);
        if prec > ff_limits.max_precision() {
            return Err(Error::ResourceLimit {
                resource: "precision",
                required: prec,
                limit: ff_limits.max_precision(),
            });
        }

        let prec_i64 = to_i64(prec, "curve local jet precision")?;
        let total_cols = checked_add(prec, k, "curve root lifting RREF matrix")?;
        let mut mat = Matrix::<F>::zeros(k, total_cols)
            .map_err(|e| Error::from_gfm_capacity(e, "curve root lifting RREF matrix"))?;
        let mut exp_ws = ExpansionWorkspace::<F>::new();
        let mut jet_buf = vec![Elem::<F>::ZERO; prec];

        for (m, basis_fn) in space.basis().iter().enumerate() {
            basis_fn
                .expand_window_into(param_0, 0, prec_i64, &mut exp_ws, &mut jet_buf)
                .map_err(Error::from_funcfield)?;
            for (u, &val) in jet_buf.iter().enumerate() {
                if !val.is_zero() {
                    mat.set(m, u, val);
                }
            }
            mat.set(m, prec + m, Elem::<F>::ONE);
        }

        let ple = Ple::decompose(mat);
        debug_assert_eq!(ple.rank(), k);
        let mut rref = Matrix::<F>::zeros(k, total_cols)
            .map_err(|e| Error::from_gfm_capacity(e, "curve root lifting RREF matrix"))?;
        ple.rref_into(&mut rref);

        let valuations = ple.col_rank_profile().to_vec();
        debug_assert_eq!(valuations.len(), k);
        debug_assert!(valuations.windows(2).all(|w| w[0] < w[1]));

        let jet_len = checked_mul(k, prec_req, "curve lifted basis jets")?;
        let mut basis_jets = alloc_zero_elems::<F>(jet_len, "curve lifted basis jets")?;
        let t_len = checked_mul(k, k, "curve basis transform")?;
        let mut transform = alloc_zero_elems::<F>(t_len, "curve basis transform")?;

        for h in 0..k {
            for u in 0..prec_req {
                basis_jets[h * prec_req + u] = rref.get(h, u);
            }
            for m in 0..k {
                transform[h * k + m] = rref.get(h, prec + m);
            }
        }

        Ok(Self {
            dimension: k,
            max_degree_bound,
            valuations,
            basis_jets,
            transform,
        })
    }

    /// Extract every distinct global root `f in L(G)` of the solved interpolant
    /// stored in `workspace.full_coeffs[0..total_cols]` with degree bound `b`
    /// and active `Y`-degree `l_act`.
    ///
    /// Writes canonical `L(G)` coordinates into `workspace.lifted_canon_coords`
    /// (`count * k`) and evaluated codewords into `workspace.lifted_codewords`
    /// (`count * n`), returning `count`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_roots_into(
        &self,
        geometry: &Geometry<F>,
        filtration: &PreparedFiltration<F>,
        root_config: &CurveRootConfig<F>,
        effective_degree: usize,
        actual_y_degree: usize,
        limits: Limits,
        workspace: &mut WorkspaceCore<F>,
    ) -> Result<usize, Error> {
        if actual_y_degree == 0 {
            return Ok(0);
        }

        let k = self.dimension;
        let b = effective_degree;
        let b_len = b + 1;
        let y_len = actual_y_degree + 1;
        let poly_stride = checked_mul(y_len, b_len, "curve BFS node polynomial")?;
        let cap_nodes = actual_y_degree.max(1);

        let max_roots = actual_y_degree.min(limits.max_output_roots());

        workspace.ensure_root_buffers(
            cap_nodes,
            y_len,
            b_len,
            k,
            geometry.code_length(),
            max_roots,
        )?;

        // Assemble initial node `P_0[j][u] = [t_0^{u - B_{b, 0}}] q_j` for `0 <= j <= l_act, 0 <= u <= b`.
        let shift_0 = filtration.p0_shift(b);
        workspace.curr_polys[..poly_stride].fill(Elem::<F>::ZERO);
        workspace.curr_coords[..k].fill(Elem::<F>::ZERO);

        let cols = filtration.columns();
        for (col_idx, col) in cols.iter().enumerate() {
            let coeff = workspace.full_coeffs[col_idx];
            if coeff.is_zero() {
                continue;
            }
            debug_assert!(col.y_power <= actual_y_degree);
            let row_off = col.y_power * b_len;
            for u in 0..b_len {
                let jet_val = filtration.jet(0, col_idx, shift_0 + u);
                if !jet_val.is_zero() {
                    workspace.curr_polys[row_off + u] =
                        workspace.curr_polys[row_off + u].add(coeff.mul(jet_val));
                }
            }
        }

        self.lift_bfs_frontier(geometry, root_config, b, actual_y_degree, limits, workspace)
    }

    /// Core BFS double-frontier root lifting from already-populated `workspace.curr_polys[0..poly_stride]`.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn lift_bfs_frontier(
        &self,
        geometry: &Geometry<F>,
        root_config: &CurveRootConfig<F>,
        effective_degree: usize,
        actual_y_degree: usize,
        limits: Limits,
        workspace: &mut WorkspaceCore<F>,
    ) -> Result<usize, Error> {
        let k = self.dimension;
        let b = effective_degree;
        let b_len = b + 1;
        let y_len = actual_y_degree + 1;
        let poly_stride = checked_mul(y_len, b_len, "curve BFS node polynomial")?;
        let max_b_len = self.max_degree_bound + 1;

        let mut curr_count = 1usize;
        let mut work_items = 0usize;

        for h in 0..k {
            let nu_h = self.valuations[h];
            let bh_jet = &self.basis_jets[h * max_b_len..h * max_b_len + b_len];
            let mut next_count = 0usize;

            for node_idx in 0..curr_count {
                work_items += 1;
                if work_items > limits.max_root_work_items() {
                    return Err(Error::ResourceLimit {
                        resource: "root work items",
                        required: work_items,
                        limit: limits.max_root_work_items(),
                    });
                }

                let src_poly_off = node_idx * poly_stride;
                let src_coord_off = node_idx * k;

                // Find minimum r = min_{0 <= j <= l_act} (v_{t_0}(P_h[j]) + j * nu_h).
                let mut min_r = usize::MAX;
                for j in 0..y_len {
                    let j_nu = j.saturating_mul(nu_h);
                    if j_nu >= min_r {
                        break;
                    }
                    let row = &workspace.curr_polys
                        [src_poly_off + j * b_len..src_poly_off + (j + 1) * b_len];
                    if let Some(val_t) = row.iter().position(|e| !e.is_zero()) {
                        let cand = val_t.saturating_add(j_nu);
                        if cand < min_r {
                            min_r = cand;
                        }
                    }
                }
                if min_r > b {
                    continue;
                }

                // Read A_h(Z) = sum_{j: j * nu_h <= min_r} P_h[j][min_r - j * nu_h] Z^j.
                let mut ah_deg = 0usize;
                let mut any_nonzero = false;
                for j in 0..y_len {
                    let j_nu = j.saturating_mul(nu_h);
                    let c = if j_nu <= min_r {
                        workspace.curr_polys[src_poly_off + j * b_len + (min_r - j_nu)]
                    } else {
                        Elem::<F>::ZERO
                    };
                    workspace.ah_coeffs[j] = c;
                    if !c.is_zero() {
                        ah_deg = j;
                        any_nonzero = true;
                    }
                }
                if !any_nonzero || ah_deg == 0 {
                    // Constant nonzero A_h(Z): 0 roots -> prune.
                    continue;
                }

                workspace.step_roots.clear();
                if ah_deg == 1 {
                    let a0 = workspace.ah_coeffs[0];
                    let a1 = workspace.ah_coeffs[1];
                    debug_assert!(!a1.is_zero());
                    workspace.step_roots.push(a0.neg().mul(a1.inv()));
                } else {
                    workspace
                        .ah_poly
                        .assign_coefficients(&workspace.ah_coeffs[..=ah_deg])?;
                    root_config.find_roots_deg_ge_2(
                        &workspace.ah_poly,
                        &mut workspace.binary_root_scratch,
                        &mut workspace.step_roots,
                    )?;
                }

                // Expand each distinct root c_h into `next` frontier.
                for r_idx in 0..workspace.step_roots.len() {
                    let c_h = workspace.step_roots[r_idx];
                    debug_assert!(
                        next_count < actual_y_degree,
                        "BFS frontier size bounded by active Y-degree"
                    );
                    let dst_poly_off = next_count * poly_stride;
                    let dst_coord_off = next_count * k;

                    // Copy lifted prefix coordinates and set coord[h] = c_h.
                    workspace.next_coords[dst_coord_off..dst_coord_off + k]
                        .copy_from_slice(&workspace.curr_coords[src_coord_off..src_coord_off + k]);
                    workspace.next_coords[dst_coord_off + h] = c_h;

                    if c_h.is_zero() {
                        workspace.next_polys[dst_poly_off..dst_poly_off + poly_stride]
                            .copy_from_slice(
                                &workspace.curr_polys[src_poly_off..src_poly_off + poly_stride],
                            );
                    } else {
                        shift_node_poly::<F>(
                            &workspace.curr_polys[src_poly_off..src_poly_off + poly_stride],
                            &mut workspace.next_polys[dst_poly_off..dst_poly_off + poly_stride],
                            bh_jet,
                            nu_h,
                            c_h,
                            actual_y_degree,
                            b,
                            &mut workspace.g_pows,
                        );
                    }
                    next_count += 1;
                }
            }

            core::mem::swap(&mut workspace.curr_polys, &mut workspace.next_polys);
            core::mem::swap(&mut workspace.curr_coords, &mut workspace.next_coords);
            curr_count = next_count;
            if curr_count == 0 {
                return Ok(0);
            }
        }

        // Leaf certification: Q(p_k) = 0 globally iff P_k[0][0..=b] == 0.
        let n = geometry.code_length();
        let eval_plan = geometry.evaluation_plan();
        let mut found = 0usize;

        for node_idx in 0..curr_count {
            let poly_off = node_idx * poly_stride;
            let row0 = &workspace.curr_polys[poly_off..poly_off + b_len];
            if row0.iter().any(|e| !e.is_zero()) {
                continue;
            }

            if found >= limits.max_output_roots() {
                return Err(Error::ResourceLimit {
                    resource: "output roots",
                    required: found + 1,
                    limit: limits.max_output_roots(),
                });
            }

            let coord_src = &workspace.curr_coords[node_idx * k..(node_idx + 1) * k];
            let canon_off = found * k;
            let canon_dst = &mut workspace.lifted_canon_coords[canon_off..canon_off + k];
            canon_dst.fill(Elem::<F>::ZERO);
            for (h, &c_h) in coord_src.iter().enumerate() {
                if !c_h.is_zero() {
                    let t_row = &self.transform[h * k..(h + 1) * k];
                    for m in 0..k {
                        let t_hm = t_row[m];
                        if !t_hm.is_zero() {
                            canon_dst[m] = canon_dst[m].add(c_h.mul(t_hm));
                        }
                    }
                }
            }

            // Belt-and-suspenders deduplication of canonical coordinate vectors.
            let mut is_dup = false;
            for prev in 0..found {
                let prev_slice = &workspace.lifted_canon_coords[prev * k..(prev + 1) * k];
                if prev_slice == &workspace.lifted_canon_coords[canon_off..canon_off + k] {
                    is_dup = true;
                    break;
                }
            }
            if is_dup {
                continue;
            }

            let cw_off = found * n;
            eval_plan
                .evaluate_slice_into(
                    &workspace.lifted_canon_coords[canon_off..canon_off + k],
                    &mut workspace.eval_ws,
                    &mut workspace.lifted_codewords[cw_off..cw_off + n],
                )
                .map_err(Error::from_funcfield)?;
            found += 1;
        }

        Ok(found)
    }
}

/// Compute `P_{h+1}(t_0, Z) = P_h(t_0, Z + c_h * b_h(t_0)) mod t_0^{b+1}` in-place
/// into `dst` using pre-allocated `g_pows` scratch.
#[allow(clippy::too_many_arguments)]
fn shift_node_poly<F: FieldBuffer>(
    src: &[Elem<F>],
    dst: &mut [Elem<F>],
    bh_jet: &[Elem<F>],
    nu_h: usize,
    c_h: Elem<F>,
    y_degree: usize,
    b: usize,
    g_pows: &mut [Elem<F>],
) {
    let b_len = b + 1;
    let y_len = y_degree + 1;

    // Precompute truncated powers g_s(t_0) = (c_h * b_h(t_0))^s mod t_0^{b+1}.
    let max_nonzero_s = b.checked_div(nu_h).map_or(y_degree, |q| y_degree.min(q));
    if max_nonzero_s >= 1 {
        // s = 1: g_1[u] = c_h * bh_jet[u] for u in nu_h..=b.
        let g1_off = b_len;
        g_pows[g1_off..g1_off + nu_h.min(b_len)].fill(Elem::<F>::ZERO);
        for u in nu_h..b_len {
            let v = bh_jet[u];
            g_pows[g1_off + u] = if v.is_zero() {
                Elem::<F>::ZERO
            } else {
                c_h.mul(v)
            };
        }
        // s >= 2: g_s = g_{s-1} * g_1 mod t_0^{b+1}.
        for s in 2..=max_nonzero_s {
            let start_prev = (s - 1) * nu_h;
            let dst_off = s * b_len;
            g_pows[dst_off..dst_off + b_len].fill(Elem::<F>::ZERO);
            let prev_off = (s - 1) * b_len;
            for u in start_prev..b_len {
                let a = g_pows[prev_off + u];
                if a.is_zero() {
                    continue;
                }
                let max_v = b - u;
                if max_v < nu_h {
                    break;
                }
                for v in nu_h..=max_v {
                    let g1_v = g_pows[g1_off + v];
                    if !g1_v.is_zero() {
                        let idx = dst_off + u + v;
                        g_pows[idx] = g_pows[idx].add(a.mul(g1_v));
                    }
                }
            }
        }
    }

    // s = 0 term: copy P_h into P_{h+1} directly.
    dst.copy_from_slice(src);

    // Accumulate s = j - i >= 1 terms: binom(j, i) * P_h[j] * g_s mod t_0^{b+1}.
    for i in 0..y_len {
        let dst_row = &mut dst[i * b_len..(i + 1) * b_len];
        let j_end = (i + max_nonzero_s).min(y_degree);
        for j in (i + 1)..=j_end {
            let s = j - i;
            let binom = binomial::<F>(j, i);
            if binom.is_zero() {
                continue;
            }
            let src_row = &src[j * b_len..(j + 1) * b_len];
            let gs_start = s * nu_h;
            let gs_row = &g_pows[s * b_len..(s + 1) * b_len];
            for (u, &p_u) in src_row.iter().enumerate() {
                if p_u.is_zero() {
                    continue;
                }
                let max_v = b - u;
                if max_v < gs_start {
                    break;
                }
                let cp = binom.mul(p_u);
                for v in gs_start..=max_v {
                    let gv = gs_row[v];
                    if !gv.is_zero() {
                        dst_row[u + v] = dst_row[u + v].add(cp.mul(gv));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use fgf::binary::Polynomial as BinPoly;
    use fgf::prime::Residue;
    use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
    use funcfield::curves;
    use funcfield::divisor::Divisor;
    use funcfield::params::Limits as FfLimits;

    use super::*;
    use crate::curve::workspace::WorkspaceCore;

    type Gf4 = FiniteField<2, 2, BinPoly<0b111>>;
    type Fp3 = FiniteField<3, 1, Residue>;

    fn build_power_q<F: FieldBuffer>(
        lifter: &PreparedRootLifter<F>,
        root_lifted_coords: &[Elem<F>],
        power: usize,
        b: usize,
    ) -> Vec<Elem<F>> {
        let k = lifter.dimension;
        let b_len = b + 1;
        let max_b_len = lifter.max_degree_bound + 1;

        // Compute f(t_0) = sum_h c_h b_h(t_0) mod t_0^{b+1}.
        let mut f_jet = vec![Elem::<F>::ZERO; b_len];
        for (h, &c_h) in root_lifted_coords.iter().enumerate().take(k) {
            if c_h.is_zero() {
                continue;
            }
            for u in 0..b_len {
                f_jet[u] = f_jet[u].add(c_h.mul(lifter.basis_jets[h * max_b_len + u]));
            }
        }

        // Compute (-f)^s mod t_0^{b+1} for s = 0..=power.
        let mut neg_f = f_jet.clone();
        for v in &mut neg_f {
            *v = v.neg();
        }
        let mut pows = vec![Elem::<F>::ZERO; (power + 1) * b_len];
        pows[0] = Elem::<F>::ONE;
        for s in 1..=power {
            for u in 0..b_len {
                let a = pows[(s - 1) * b_len + u];
                if a.is_zero() {
                    continue;
                }
                for v in 0..=(b - u) {
                    let bv = neg_f[v];
                    if !bv.is_zero() {
                        pows[s * b_len + u + v] = pows[s * b_len + u + v].add(a.mul(bv));
                    }
                }
            }
        }

        // (Y - f)^power = sum_{j=0..=power} binom(power, j) * (-f)^{power - j} * Y^j.
        let mut out = vec![Elem::<F>::ZERO; (power + 1) * b_len];
        for j in 0..=power {
            let coeff = binomial::<F>(power, j);
            if coeff.is_zero() {
                continue;
            }
            let s = power - j;
            for u in 0..b_len {
                out[j * b_len + u] = coeff.mul(pows[s * b_len + u]);
            }
        }
        out
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn inseparable_power_and_work_item_limits_char2_and_char3() {
        let ff = FfLimits::new();

        // 1. Char 2: Hermitian over GF(4), Q(Y) = (Y - f)^2 (purely inseparable!).
        let h4 = curves::hermitian::<Gf4>(ff).unwrap().into_field();
        let p_inf = h4.infinite_places()[0].clone();
        let places: Vec<_> = h4
            .rational_places(ff)
            .unwrap()
            .into_iter()
            .filter(|p| p.key() != p_inf.key())
            .collect();
        let space = h4
            .riemann_roch_space(&Divisor::from_place(p_inf, 3), ff)
            .unwrap();
        let geom = Geometry::new(space, places, ff).unwrap();
        let b = 6usize;
        let lifter = PreparedRootLifter::new(&geom, b, ff).unwrap();
        let k = geom.dimension();
        let target_lifted = [
            Elem::<Gf4>::from_index(2).unwrap(),
            Elem::<Gf4>::from_index(3).unwrap(),
            Elem::<Gf4>::from_index(1).unwrap(),
        ];
        let q_insep = build_power_q(&lifter, &target_lifted, 2, b);

        let mut ws = WorkspaceCore::<Gf4>::empty_for_test();
        ws.ensure_root_buffers(2, 3, b + 1, k, geom.code_length(), 4)
            .unwrap();
        ws.curr_polys[..q_insep.len()].copy_from_slice(&q_insep);
        ws.curr_coords[..k].fill(Elem::<Gf4>::ZERO);

        // Tight work-item bound k * l = 6 must succeed!
        let tight_ok = Limits::new(8, 8, 1000, usize::MAX, usize::MAX, k * 2, 4);
        let found = lifter
            .lift_bfs_frontier(&geom, &CurveRootConfig::binary(), b, 2, tight_ok, &mut ws)
            .unwrap();
        assert_eq!(found, 1);

        // Verify lifted canonical coordinates match T^T * target_lifted.
        let mut expected = vec![Elem::<Gf4>::ZERO; k];
        for h in 0..k {
            for m in 0..k {
                expected[m] = expected[m].add(target_lifted[h].mul(lifter.transform[h * k + m]));
            }
        }
        assert_eq!(&ws.lifted_canon_coords[..k], expected.as_slice());

        // Tighter work-item bound 1 triggers ResourceLimit cleanly.
        ws.curr_polys[..q_insep.len()].copy_from_slice(&q_insep);
        ws.curr_coords[..k].fill(Elem::<Gf4>::ZERO);
        let tight_fail = Limits::new(8, 8, 1000, usize::MAX, usize::MAX, 1, 4);
        assert!(matches!(
            lifter.lift_bfs_frontier(&geom, &CurveRootConfig::binary(), b, 2, tight_fail, &mut ws),
            Err(Error::ResourceLimit {
                resource: "root work items",
                ..
            })
        ));

        // Tight max_output_roots = 0 triggers ResourceLimit cleanly.
        ws.curr_polys[..q_insep.len()].copy_from_slice(&q_insep);
        ws.curr_coords[..k].fill(Elem::<Gf4>::ZERO);
        let zero_roots = Limits::new(8, 8, 1000, usize::MAX, usize::MAX, 100, 0);
        assert!(matches!(
            lifter.lift_bfs_frontier(&geom, &CurveRootConfig::binary(), b, 2, zero_roots, &mut ws),
            Err(Error::ResourceLimit {
                resource: "output roots",
                ..
            })
        ));

        // 2. Char 3: Projective line over F_3, Q(Y) = (Y - f)^3 (purely inseparable in char 3!).
        let p1 = curves::projective_line::<Fp3>().unwrap().into_field();
        let inf3 = p1.infinite_places()[0].clone();
        let fin3: Vec<_> = p1
            .rational_places(ff)
            .unwrap()
            .into_iter()
            .filter(|p| p.key() != inf3.key())
            .collect();
        let sp3 = p1
            .riemann_roch_space(&Divisor::from_place(inf3, 1), ff)
            .unwrap();
        let g3 = Geometry::new(sp3, fin3, ff).unwrap();
        let b3 = 3usize;
        let lift3 = PreparedRootLifter::new(&g3, b3, ff).unwrap();
        let target3 = [
            Elem::<Fp3>::from_index(1).unwrap(),
            Elem::<Fp3>::from_index(2).unwrap(),
        ];
        let q3 = build_power_q(&lift3, &target3, 3, b3);
        let mut ws3 = WorkspaceCore::<Fp3>::empty_for_test();
        ws3.ensure_root_buffers(3, 4, b3 + 1, g3.dimension(), g3.code_length(), 4)
            .unwrap();
        ws3.curr_polys[..q3.len()].copy_from_slice(&q3);
        ws3.curr_coords[..g3.dimension()].fill(Elem::<Fp3>::ZERO);
        let found3 = lift3
            .lift_bfs_frontier(
                &g3,
                &CurveRootConfig::generic(),
                b3,
                3,
                Limits::new(8, 8, 1000, usize::MAX, usize::MAX, g3.dimension() * 3, 4),
                &mut ws3,
            )
            .unwrap();
        assert_eq!(found3, 1);

        // 3. Y-constant nonzero Q (l_act == 0) returns 0 roots immediately.
        let mut ws_const = WorkspaceCore::<Gf4>::empty_for_test();
        let filt = PreparedFiltration::new_pinned(
            &geom,
            crate::curve::params::Bounds::new(1, b),
            1,
            true,
            Limits::new(8, 8, 1000, usize::MAX, usize::MAX, 100, 4),
            ff,
        )
        .unwrap();
        let res0 = lifter
            .extract_roots_into(
                &geom,
                &filt,
                &CurveRootConfig::binary(),
                b,
                0,
                tight_ok,
                &mut ws_const,
            )
            .unwrap();
        assert_eq!(res0, 0);

        // 4. Lifter precision limit checks (`prec_req > max_precision` and `inj_cutoff > max_precision`).
        assert!(matches!(
            PreparedRootLifter::new(&geom, 10, ff.with_max_precision(5)),
            Err(Error::ResourceLimit {
                resource: "precision",
                ..
            })
        ));
        assert!(matches!(
            PreparedRootLifter::new(&geom, 0, ff.with_max_precision(1)),
            Err(Error::ResourceLimit { .. })
        ));

        // 5. Large odd-char `base_field_roots` path when `out.capacity() == 0` on Mersenne31.
        let p1_m = curves::projective_line::<fgf::prime::Mersenne31>()
            .unwrap()
            .into_field();
        let m_poly = Polynomial::<fgf::prime::Mersenne31>::from_coefficients(&[
            Elem::<fgf::prime::Mersenne31>::from_raw(2),
            Elem::<fgf::prime::Mersenne31>::from_raw(3).neg(),
            Elem::<fgf::prime::Mersenne31>::ONE,
        ])
        .unwrap(); // (Z - 1)(Z - 2)
        let _ = p1_m;
        let mut out_m = Vec::new();
        let mut scratch_m = BinaryRootScratch::new();
        CurveRootConfig::generic()
            .find_roots_deg_ge_2(&m_poly, &mut scratch_m, &mut out_m)
            .unwrap();
        assert_eq!(out_m.len(), 2);
    }
}
