//! Unified reusable scratch workspace for curve interpolation and hard/soft list decoding.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer};
use funcfield::space::EvaluationWorkspace;
use gfm::dense::{Matrix, Ple};
use poly_ring::poly::Polynomial;
use poly_ring::roots::BinaryRootScratch;

use crate::error::Error;
use crate::evaluate::EvalScratch;
use crate::geometry::checked_mul;
use crate::interpolation::MultiplicityMatrix;
use crate::kv::assignment::AssignmentScratch;
use crate::list::Metrics;

/// Internal solver, root-lifting, and scoring scratch separated from `kv_assigned`
/// so `KvDecoder` can borrow `kv_assigned.as_view()` alongside `&mut core` with
/// zero allocations.
#[derive(Debug)]
pub(crate) struct WorkspaceCore<F: FieldBuffer> {
    pub(crate) ple: Option<Ple<F>>,
    pub(crate) rref: Option<Matrix<F>>,
    pub(crate) active_cols_map: Vec<usize>,
    pub(crate) full_coeffs: Vec<Elem<F>>,
    pub(crate) y_powers: Vec<Elem<F>>,

    pub(crate) curr_polys: Vec<Elem<F>>,
    pub(crate) next_polys: Vec<Elem<F>>,
    pub(crate) curr_coords: Vec<Elem<F>>,
    pub(crate) next_coords: Vec<Elem<F>>,
    pub(crate) ah_coeffs: Vec<Elem<F>>,
    pub(crate) ah_poly: Polynomial<F>,
    pub(crate) step_roots: Vec<Elem<F>>,
    pub(crate) binary_root_scratch: BinaryRootScratch<F>,
    pub(crate) g_pows: Vec<Elem<F>>,
    pub(crate) lifted_canon_coords: Vec<Elem<F>>,
    pub(crate) lifted_codewords: Vec<Elem<F>>,
    pub(crate) eval_ws: EvaluationWorkspace<F>,

    pub(crate) erased_mask: Vec<bool>,
    pub(crate) scored_indices: Vec<usize>,
    pub(crate) scored_distances: Vec<usize>,
    pub(crate) scored_metrics: Vec<Metrics>,
    pub(crate) eval_scratch: EvalScratch<F>,
}

/// Caller-owned reusable workspace for [`crate::curve::Interpolator`],
/// [`crate::curve::GsDecoder`], and [`crate::curve::KvDecoder`].
#[derive(Debug)]
pub struct Workspace<F: FieldBuffer> {
    pub(crate) core: WorkspaceCore<F>,
    pub(crate) kv_assignment: AssignmentScratch<F>,
    pub(crate) kv_assigned: MultiplicityMatrix<F>,
}

pub(crate) struct SolverParts<'a, F: FieldBuffer> {
    pub(crate) ple: &'a mut Ple<F>,
    pub(crate) rref: &'a mut Matrix<F>,
    pub(crate) active_map: &'a [usize],
    pub(crate) y_powers: &'a mut [Elem<F>],
    pub(crate) full_coeffs: &'a mut [Elem<F>],
}

impl<F: FieldBuffer> WorkspaceCore<F> {
    #[cfg(test)]
    pub(crate) const fn empty_for_test() -> Self {
        Self::empty()
    }

    const fn empty() -> Self {
        Self {
            ple: None,
            rref: None,
            active_cols_map: Vec::new(),
            full_coeffs: Vec::new(),
            y_powers: Vec::new(),
            curr_polys: Vec::new(),
            next_polys: Vec::new(),
            curr_coords: Vec::new(),
            next_coords: Vec::new(),
            ah_coeffs: Vec::new(),
            ah_poly: Polynomial::zero(),
            step_roots: Vec::new(),
            binary_root_scratch: BinaryRootScratch::new(),
            g_pows: Vec::new(),
            lifted_canon_coords: Vec::new(),
            lifted_codewords: Vec::new(),
            eval_ws: EvaluationWorkspace::new(),
            erased_mask: Vec::new(),
            scored_indices: Vec::new(),
            scored_distances: Vec::new(),
            scored_metrics: Vec::new(),
            eval_scratch: EvalScratch::new(),
        }
    }

    pub(crate) fn ensure_interpolation_buffers(
        &mut self,
        total_cols: usize,
        max_y_degree: usize,
    ) -> Result<(), Error> {
        reserve_exact_if_needed(
            &mut self.active_cols_map,
            total_cols,
            "curve active columns",
        )?;
        ensure_len_copy(
            &mut self.full_coeffs,
            total_cols,
            Elem::<F>::ZERO,
            "curve interpolant coefficients",
        )?;
        ensure_len_copy(
            &mut self.y_powers,
            max_y_degree + 1,
            Elem::<F>::ZERO,
            "curve Hasse symbol powers",
        )?;
        Ok(())
    }

    pub(crate) fn ensure_ple_shape(
        &mut self,
        min_rows: usize,
        min_cols: usize,
        target_cols: usize,
    ) -> Result<(), Error> {
        let needs_alloc = match (&self.ple, &self.rref) {
            (Some(ple), Some(rref)) => {
                ple.rows() < min_rows
                    || ple.cols() < min_cols
                    || rref.rows() != ple.rows()
                    || rref.cols() != ple.cols()
            }
            _ => true,
        };
        if needs_alloc {
            let rows = self
                .ple
                .as_ref()
                .map_or(min_rows, |p| p.rows().max(min_rows));
            let cols = self.ple.as_ref().map_or(target_cols.max(min_cols), |p| {
                p.cols().max(target_cols).max(min_cols)
            });
            let mat = Matrix::<F>::zeros(rows, cols)
                .map_err(|e| Error::from_gfm_capacity(e, "curve interpolation PLE matrix"))?;
            let rref = Matrix::<F>::zeros(rows, cols)
                .map_err(|e| Error::from_gfm_capacity(e, "curve interpolation RREF matrix"))?;
            self.ple = Some(Ple::decompose(mat));
            self.rref = Some(rref);
        }
        Ok(())
    }

    pub(crate) fn solver_parts_mut(&mut self, y_len: usize) -> SolverParts<'_, F> {
        SolverParts {
            ple: self.ple.as_mut().expect("PLE initialized"),
            rref: self.rref.as_mut().expect("RREF initialized"),
            active_map: &self.active_cols_map,
            y_powers: &mut self.y_powers[..y_len],
            full_coeffs: &mut self.full_coeffs,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_root_buffers(
        &mut self,
        cap_nodes: usize,
        y_len: usize,
        b_len: usize,
        dimension: usize,
        code_length: usize,
        max_roots: usize,
    ) -> Result<(), Error> {
        let poly_stride = checked_mul(y_len, b_len, "curve BFS polynomial stride")?;
        let frontier_polys = checked_mul(cap_nodes, poly_stride, "curve BFS frontier polynomials")?;
        let frontier_coords = checked_mul(cap_nodes, dimension, "curve BFS frontier coordinates")?;
        let canon_elems = checked_mul(max_roots, dimension, "curve lifted coordinates")?;
        let cw_elems = checked_mul(max_roots, code_length, "curve lifted codewords")?;

        ensure_len_copy(
            &mut self.curr_polys,
            frontier_polys,
            Elem::<F>::ZERO,
            "curve BFS curr polynomials",
        )?;
        ensure_len_copy(
            &mut self.next_polys,
            frontier_polys,
            Elem::<F>::ZERO,
            "curve BFS next polynomials",
        )?;
        ensure_len_copy(
            &mut self.curr_coords,
            frontier_coords,
            Elem::<F>::ZERO,
            "curve BFS curr coordinates",
        )?;
        ensure_len_copy(
            &mut self.next_coords,
            frontier_coords,
            Elem::<F>::ZERO,
            "curve BFS next coordinates",
        )?;
        ensure_len_copy(
            &mut self.ah_coeffs,
            y_len,
            Elem::<F>::ZERO,
            "curve step polynomial coefficients",
        )?;
        if self.ah_poly.retained_capacity_bytes() < y_len.saturating_mul(F::BYTES) {
            self.ah_poly.resize_coefficients(y_len)?;
            self.ah_poly.set_zero();
        }
        reserve_exact_if_needed(&mut self.step_roots, y_len, "curve step roots")?;
        ensure_len_copy(
            &mut self.g_pows,
            poly_stride,
            Elem::<F>::ZERO,
            "curve truncated shift powers",
        )?;
        ensure_len_copy(
            &mut self.lifted_canon_coords,
            canon_elems,
            Elem::<F>::ZERO,
            "curve lifted coordinates",
        )?;
        ensure_len_copy(
            &mut self.lifted_codewords,
            cw_elems,
            Elem::<F>::ZERO,
            "curve lifted codewords",
        )?;
        Ok(())
    }
}

impl<F: FieldBuffer> Workspace<F> {
    pub(crate) fn for_interpolator(
        max_rows: usize,
        total_cols: usize,
        max_y_degree: usize,
    ) -> Result<Self, Error> {
        let mut core = WorkspaceCore::empty();
        core.ensure_interpolation_buffers(total_cols, max_y_degree)?;
        if max_rows > 0 && total_cols > 0 {
            core.ensure_ple_shape(max_rows, total_cols, total_cols)?;
        }
        Ok(Self {
            core,
            kv_assignment: AssignmentScratch::new(),
            kv_assigned: MultiplicityMatrix::with_capacity(0, 0)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_decoder(
        max_rows: usize,
        total_cols: usize,
        max_y_degree: usize,
        max_degree_bound: usize,
        dimension: usize,
        code_length: usize,
        max_roots: usize,
        assigned: Option<MultiplicityMatrix<F>>,
    ) -> Result<Self, Error> {
        let mut ws = Self::for_interpolator(max_rows, total_cols, max_y_degree)?;
        let cap_nodes = max_y_degree.max(1);
        let y_len = max_y_degree + 1;
        let b_len = max_degree_bound + 1;
        ws.core
            .ensure_root_buffers(cap_nodes, y_len, b_len, dimension, code_length, max_roots)?;
        ws.core.eval_ws =
            EvaluationWorkspace::with_capacity(code_length).map_err(Error::from_funcfield)?;
        ensure_len_copy(
            &mut ws.core.erased_mask,
            code_length,
            false,
            "curve erasure mask",
        )?;
        reserve_exact_if_needed(
            &mut ws.core.scored_indices,
            max_roots,
            "curve candidate indices",
        )?;
        reserve_exact_if_needed(
            &mut ws.core.scored_distances,
            max_roots,
            "curve candidate distances",
        )?;
        reserve_exact_if_needed(
            &mut ws.core.scored_metrics,
            max_roots,
            "curve candidate metrics",
        )?;
        if let Some(mat) = assigned {
            ws.kv_assigned = mat;
        }
        Ok(ws)
    }
}

pub(crate) fn check_curve_scratch_budget<F: FieldBuffer>(
    max_rows: usize,
    total_cols: usize,
    max_y_degree: usize,
    max_degree_bound: usize,
    include_root_frontier: bool,
    limits: crate::params::Limits,
) -> Result<(), Error> {
    let ple_elems = checked_mul(max_rows, total_cols, "curve PLE matrix")?;
    let solver_bytes = checked_mul(
        checked_mul(ple_elems, 2, "curve PLE and RREF matrices")?,
        F::BYTES,
        "curve PLE and RREF matrices",
    )?;
    let root_bytes = if include_root_frontier {
        let cap_nodes = max_y_degree.max(1);
        let poly_stride = checked_mul(max_y_degree + 1, max_degree_bound + 1, "curve BFS stride")?;
        let frontier_elems = checked_mul(
            checked_mul(cap_nodes, poly_stride, "curve BFS frontier")?,
            2,
            "curve BFS double frontier",
        )?;
        checked_mul(frontier_elems, F::BYTES, "curve BFS double frontier")?
    } else {
        0
    };
    let total_scratch = solver_bytes
        .checked_add(root_bytes)
        .ok_or(Error::GeometryOverflow {
            resource: "curve scratch bytes",
        })?;
    if total_scratch > limits.max_scratch_bytes() {
        return Err(Error::ResourceLimit {
            resource: "scratch_bytes",
            required: total_scratch,
            limit: limits.max_scratch_bytes(),
        });
    }
    Ok(())
}

pub(crate) fn reserve_exact_if_needed<T>(
    buf: &mut Vec<T>,
    needed: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.capacity() < needed {
        let bytes = checked_mul(needed, core::mem::size_of::<T>(), resource)?;
        if bytes > isize::MAX as usize {
            return Err(Error::GeometryOverflow { resource });
        }
        buf.try_reserve_exact(needed - buf.len())
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    Ok(())
}

pub(crate) fn ensure_len_copy<T: Copy>(
    buf: &mut Vec<T>,
    needed: usize,
    fill: T,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.len() < needed {
        reserve_exact_if_needed(buf, needed, resource)?;
        buf.resize(needed, fill);
    }
    Ok(())
}
