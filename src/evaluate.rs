//! Candidate evaluation, multiplicity scoring, and likelihood computation helpers.

use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};
use poly_ring::eval::{MultiplicityPlan, MultiplicityScratch};
use poly_ring::poly::Polynomial;
use softmetric::qary::QaryView;

use crate::domain::{GeometryScratch, PreparedGeometry};
use crate::error::Error;
use crate::geometry::checked_mul;
use crate::interpolation::MatrixView;
use crate::kv::{Omitted, SparseSymbol, SparseView};
use crate::list::{ExactScore, Metrics};

/// Reusable scratch storage for candidate evaluation and hard/soft scoring.
#[derive(Debug)]
pub(crate) struct EvalScratch<F: FieldBuffer> {
    pub(crate) evals: Vec<Elem<F>>,
    pub(crate) mult_points: Vec<Elem<F>>,
    pub(crate) mult_plan: Option<MultiplicityPlan<F>>,
    pub(crate) mult_scratch: Option<MultiplicityScratch<F>>,
    pub(crate) mult_weights: Vec<usize>,
    pub(crate) mult_max_coeffs: usize,
    pub(crate) mult_max_batch: usize,
    pub(crate) mult_coeffs_buf: Vec<u8>,
    pub(crate) mult_out_buf: Vec<u8>,
    pub(crate) single_evals: Vec<Elem<F>>,
    pub(crate) hard_decisions: Vec<Elem<F>>,
    pub(crate) sparse_hard: Vec<Option<Elem<F>>>,
    pub(crate) informative: Vec<bool>,
}

impl<F: FieldBuffer> EvalScratch<F> {
    #[allow(dead_code)]
    pub(crate) const fn new() -> Self {
        Self {
            evals: Vec::new(),
            mult_points: Vec::new(),
            mult_plan: None,
            mult_scratch: None,
            mult_weights: Vec::new(),
            mult_max_coeffs: 0,
            mult_max_batch: 0,
            mult_coeffs_buf: Vec::new(),
            mult_out_buf: Vec::new(),
            single_evals: Vec::new(),
            hard_decisions: Vec::new(),
            sparse_hard: Vec::new(),
            informative: Vec::new(),
        }
    }
}

#[allow(dead_code)]
pub(crate) fn evaluate_candidates_into<F: FieldBuffer>(
    geometry: &PreparedGeometry<F>,
    geom_scratch: &mut GeometryScratch<F>,
    candidates: &[Polynomial<F>],
    max_coefficients: usize,
    eval_scratch: &mut EvalScratch<F>,
) -> Result<(), Error> {
    if candidates.is_empty() {
        eval_scratch.evals.clear();
        return Ok(());
    }
    if geometry.evaluate_batch_into(candidates, geom_scratch, &mut eval_scratch.evals)? {
        return Ok(());
    }

    let n = geometry.len();
    if candidates.len() == 1 {
        geometry.evaluate_into(&candidates[0], geom_scratch, &mut eval_scratch.single_evals)?;
        reserve_exact_clear(
            &mut eval_scratch.evals,
            n,
            "single candidate evaluation outputs",
        )?;
        eval_scratch
            .evals
            .extend_from_slice(&eval_scratch.single_evals);
        return Ok(());
    }

    evaluate_generic_batch_into(
        geometry.points(),
        candidates,
        max_coefficients,
        eval_scratch,
    )
}

fn evaluate_generic_batch_into<F: FieldBuffer>(
    points: &[Elem<F>],
    candidates: &[Polynomial<F>],
    max_coefficients: usize,
    eval_scratch: &mut EvalScratch<F>,
) -> Result<(), Error> {
    let n = points.len();
    let actual_max_coeffs = candidates
        .iter()
        .map(Polynomial::coefficient_count)
        .max()
        .unwrap_or(0);
    let req_plan_coeffs = max_coefficients.max(actual_max_coeffs);
    let batch = candidates.len();

    let need_plan = eval_scratch.mult_plan.is_none()
        || eval_scratch.mult_points.as_slice() != points
        || eval_scratch.mult_max_coeffs < req_plan_coeffs;
    if need_plan {
        reserve_exact_clear(
            &mut eval_scratch.mult_points,
            n,
            "multiplicity evaluation points",
        )?;
        eval_scratch.mult_points.extend_from_slice(points);
        reserve_exact_clear(
            &mut eval_scratch.mult_weights,
            n,
            "multiplicity evaluation weights",
        )?;
        eval_scratch.mult_weights.resize(n, 1);

        let plan = MultiplicityPlan::new(
            &eval_scratch.mult_points,
            &eval_scratch.mult_weights,
            req_plan_coeffs,
        )?;
        let scratch = plan.scratch(batch)?;
        eval_scratch.mult_plan = Some(plan);
        eval_scratch.mult_scratch = Some(scratch);
        eval_scratch.mult_max_coeffs = req_plan_coeffs;
        eval_scratch.mult_max_batch = batch;
    } else if eval_scratch.mult_scratch.is_none() || eval_scratch.mult_max_batch < batch {
        let plan = eval_scratch
            .mult_plan
            .as_ref()
            .expect("cached MultiplicityPlan must exist");
        eval_scratch.mult_scratch = Some(plan.scratch(batch)?);
        eval_scratch.mult_max_batch = batch;
    }

    let row_len = checked_mul(batch, F::BYTES, "multiplicity batch row")?;
    let input_bytes = checked_mul(actual_max_coeffs, row_len, "multiplicity batch input")?;
    let output_bytes = checked_mul(n, row_len, "multiplicity batch output")?;

    ensure_byte_len(
        &mut eval_scratch.mult_coeffs_buf,
        input_bytes,
        "multiplicity batch input",
    )?;
    eval_scratch.mult_coeffs_buf[..input_bytes].fill(0);
    ensure_byte_len(
        &mut eval_scratch.mult_out_buf,
        output_bytes,
        "multiplicity batch output",
    )?;

    for (c, candidate) in candidates.iter().enumerate() {
        let packed = candidate.as_packed();
        let lane_off = c * F::BYTES;
        for deg in 0..candidate.coefficient_count() {
            let src_off = deg * F::BYTES;
            let dst_off = deg * row_len + lane_off;
            eval_scratch.mult_coeffs_buf[dst_off..dst_off + F::BYTES]
                .copy_from_slice(&packed[src_off..src_off + F::BYTES]);
        }
    }

    let plan = eval_scratch
        .mult_plan
        .as_ref()
        .expect("MultiplicityPlan initialized");
    let mult_scratch = eval_scratch
        .mult_scratch
        .as_mut()
        .expect("MultiplicityScratch initialized");
    debug_assert_eq!(plan.total_weight(), n);
    plan.evaluate_batch_into(
        &eval_scratch.mult_coeffs_buf[..input_bytes],
        actual_max_coeffs,
        batch,
        mult_scratch,
        &mut eval_scratch.mult_out_buf[..output_bytes],
    )?;

    let total_out = checked_mul(batch, n, "multiplicity batch outputs")?;
    reserve_exact_clear(&mut eval_scratch.evals, total_out, "multiplicity outputs")?;
    for c in 0..batch {
        let lane_off = c * F::BYTES;
        for i in 0..n {
            let offset = i * row_len + lane_off;
            eval_scratch.evals.push(F::decode(
                &eval_scratch.mult_out_buf[offset..offset + F::BYTES],
            ));
        }
    }
    Ok(())
}

#[allow(dead_code)]
#[track_caller]
#[must_use]
pub(crate) fn score_hard_slice<F: FieldBuffer>(evals: &[Elem<F>], received: &[Elem<F>]) -> usize {
    assert_eq!(
        evals.len(),
        received.len(),
        "score_hard_slice: evaluation length {} does not match received length {}",
        evals.len(),
        received.len()
    );
    evals
        .iter()
        .zip(received)
        .filter(|(eval, recv)| eval != recv)
        .count()
}

#[allow(dead_code)]
#[track_caller]
pub(crate) fn prepare_dense_hard<F: FieldBuffer>(
    qary: QaryView<'_, F>,
    scratch: &mut EvalScratch<F>,
) {
    let n = qary.rows();
    scratch.hard_decisions.clear();
    scratch.informative.clear();
    if scratch.hard_decisions.capacity() < n {
        scratch.hard_decisions.reserve(n);
    }
    if scratch.informative.capacity() < n {
        scratch.informative.reserve(n);
    }
    for i in 0..n {
        let slice = qary.row(i).expect("validated qary row").as_slice();
        let mut best_idx = 0usize;
        let mut best_val = slice[0];
        let mut all_zero = slice[0] == 0.0;
        for (idx, &val) in slice.iter().enumerate().skip(1) {
            if val != 0.0 {
                all_zero = false;
            }
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        let idx_u128 = u128::try_from(best_idx).expect("symbol index fits u128");
        scratch
            .hard_decisions
            .push(Elem::<F>::from_index(idx_u128).expect("validated qary symbol index"));
        scratch.informative.push(!all_zero);
    }
}

#[allow(dead_code)]
#[track_caller]
pub(crate) fn score_soft_dense<F: FieldBuffer>(
    evals: &[Elem<F>],
    qary: QaryView<'_, F>,
    matrix: MatrixView<'_, F>,
    weighted_degree: usize,
    uniform_policy_erase: bool,
    hard_scratch: &mut EvalScratch<F>,
) -> Option<Metrics> {
    prepare_dense_hard(qary, hard_scratch);
    score_soft_dense_prepared(
        evals,
        qary,
        matrix,
        weighted_degree,
        uniform_policy_erase,
        hard_scratch,
    )
}

#[allow(dead_code)]
#[track_caller]
pub(crate) fn score_soft_dense_prepared<F: FieldBuffer>(
    evals: &[Elem<F>],
    qary: QaryView<'_, F>,
    matrix: MatrixView<'_, F>,
    weighted_degree: usize,
    uniform_policy_erase: bool,
    hard_scratch: &EvalScratch<F>,
) -> Option<Metrics> {
    assert_eq!(
        evals.len(),
        qary.rows(),
        "score_soft_dense: evals length {} does not match qary rows {}",
        evals.len(),
        qary.rows()
    );
    assert_eq!(
        hard_scratch.hard_decisions.len(),
        qary.rows(),
        "score_soft_dense_prepared: prepared hard decisions mismatch qary rows"
    );
    score_soft_with(
        evals,
        matrix,
        weighted_degree,
        uniform_policy_erase,
        &hard_scratch.informative,
        |i, sym| qary.row(i).expect("validated qary row").log_likelihood(sym),
        |i, sym| sym != hard_scratch.hard_decisions[i],
    )
}

#[allow(dead_code)]
#[track_caller]
pub(crate) fn prepare_sparse_hard<F: FieldBuffer>(
    sparse: SparseView<'_, F>,
    scratch: &mut EvalScratch<F>,
) {
    let n = sparse.rows();
    scratch.sparse_hard.clear();
    scratch.informative.clear();
    if scratch.sparse_hard.capacity() < n {
        scratch.sparse_hard.reserve(n);
    }
    if scratch.informative.capacity() < n {
        scratch.informative.reserve(n);
    }
    for i in 0..n {
        let row = sparse.row(i).expect("validated sparse row");
        let omitted = sparse.omitted(i).expect("validated sparse omitted");
        let (hard, is_inf) = sparse_row_hard_and_informative(row, omitted);
        scratch.sparse_hard.push(hard);
        scratch.informative.push(is_inf);
    }
}

#[allow(dead_code)]
#[track_caller]
pub(crate) fn score_soft_sparse<F: FieldBuffer>(
    evals: &[Elem<F>],
    sparse: SparseView<'_, F>,
    matrix: MatrixView<'_, F>,
    weighted_degree: usize,
    uniform_policy_erase: bool,
    hard_scratch: &mut EvalScratch<F>,
) -> Option<Metrics> {
    prepare_sparse_hard(sparse, hard_scratch);
    score_soft_sparse_prepared(
        evals,
        sparse,
        matrix,
        weighted_degree,
        uniform_policy_erase,
        hard_scratch,
    )
}

#[allow(dead_code)]
#[track_caller]
pub(crate) fn score_soft_sparse_prepared<F: FieldBuffer>(
    evals: &[Elem<F>],
    sparse: SparseView<'_, F>,
    matrix: MatrixView<'_, F>,
    weighted_degree: usize,
    uniform_policy_erase: bool,
    hard_scratch: &EvalScratch<F>,
) -> Option<Metrics> {
    assert_eq!(
        evals.len(),
        sparse.rows(),
        "score_soft_sparse: evals length {} does not match sparse rows {}",
        evals.len(),
        sparse.rows()
    );
    assert_eq!(
        hard_scratch.sparse_hard.len(),
        sparse.rows(),
        "score_soft_sparse_prepared: prepared sparse hard decisions mismatch sparse rows"
    );
    score_soft_with(
        evals,
        matrix,
        weighted_degree,
        uniform_policy_erase,
        &hard_scratch.informative,
        |i, sym| {
            sparse
                .log_likelihood(i, sym)
                .expect("validated sparse coordinate")
        },
        |i, sym| hard_scratch.sparse_hard[i] != Some(sym),
    )
}

fn score_soft_with<F: FieldBuffer>(
    evals: &[Elem<F>],
    matrix: MatrixView<'_, F>,
    weighted_degree: usize,
    uniform_policy_erase: bool,
    informative: &[bool],
    mut log_likelihood_at: impl FnMut(usize, Elem<F>) -> f32,
    mut differs_from_hard_at: impl FnMut(usize, Elem<F>) -> bool,
) -> Option<Metrics> {
    assert_eq!(
        evals.len(),
        matrix.rows(),
        "score_soft: evals length {} does not match matrix rows {}",
        evals.len(),
        matrix.rows()
    );
    assert_eq!(
        informative.len(),
        evals.len(),
        "score_soft: informative length mismatch"
    );

    let mut likelihood = ExactScore::ZERO;
    let mut multiplicity_score = 0usize;
    let mut distance = 0usize;

    for (i, &sym) in evals.iter().enumerate() {
        let ll = log_likelihood_at(i, sym);
        if ll == f32::NEG_INFINITY {
            return None;
        }
        debug_assert!(ll.is_finite() && ll <= 0.0);
        if ll != 0.0 {
            likelihood.add_neg_log_f32(-ll);
        }

        let mrow = matrix.row(i).expect("validated matrix row");
        if let Ok(pos) = mrow.binary_search_by_key(&sym.to_index(), |entry| entry.symbol.to_index())
        {
            multiplicity_score += mrow[pos].multiplicity;
        }

        if (!uniform_policy_erase || informative[i]) && differs_from_hard_at(i, sym) {
            distance += 1;
        }
    }

    let certified = multiplicity_score > weighted_degree;
    Some(Metrics::Soft {
        distance,
        multiplicity_score,
        likelihood,
        certified,
    })
}

fn canonical_ll(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

fn sparse_row_hard_and_informative<F: FieldBuffer>(
    row: &[SparseSymbol<F>],
    omitted: Omitted,
) -> (Option<Elem<F>>, bool) {
    match omitted {
        Omitted::Background(0.0) => {
            if row.iter().all(|entry| entry.log_likelihood == 0.0) {
                return (Elem::<F>::from_index(0).ok(), false);
            }
            let mut candidate = 0_u128;
            while candidate < F::ORDER {
                let blocked = row.iter().any(|entry| {
                    entry.symbol.to_index() == candidate && entry.log_likelihood != 0.0
                });
                if !blocked {
                    return (Elem::<F>::from_index(candidate).ok(), true);
                }
                candidate += 1;
            }
            (None, true)
        }
        Omitted::Impossible | Omitted::Background(_) => {
            if (row.len() as u128) == F::ORDER
                && row.iter().all(|entry| entry.log_likelihood == 0.0)
            {
                return (Elem::<F>::from_index(0).ok(), false);
            }
            let mut best: Option<&SparseSymbol<F>> = None;
            for entry in row {
                let take = match best {
                    None => true,
                    Some(prev) => {
                        match canonical_ll(entry.log_likelihood)
                            .total_cmp(&canonical_ll(prev.log_likelihood))
                        {
                            core::cmp::Ordering::Greater => true,
                            core::cmp::Ordering::Equal => {
                                entry.symbol.to_index() < prev.symbol.to_index()
                            }
                            core::cmp::Ordering::Less => false,
                        }
                    }
                };
                if take {
                    best = Some(entry);
                }
            }
            match best {
                Some(entry) => (Some(entry.symbol), true),
                None => match omitted {
                    Omitted::Background(_) => (Elem::<F>::from_index(0).ok(), true),
                    _ => (None, true),
                },
            }
        }
    }
}

fn ensure_byte_len(
    buf: &mut Vec<u8>,
    required: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if buf.len() < required {
        if required > isize::MAX as usize {
            return Err(Error::GeometryOverflow { resource });
        }
        let extra = required - buf.len();
        buf.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes: required })?;
        buf.resize(required, 0);
    }
    Ok(())
}

fn reserve_exact_clear<T>(
    buf: &mut Vec<T>,
    required: usize,
    resource: &'static str,
) -> Result<(), Error> {
    buf.clear();
    if buf.capacity() < required {
        let bytes = checked_mul(required, core::mem::size_of::<T>(), resource)?;
        if bytes > isize::MAX as usize {
            return Err(Error::GeometryOverflow { resource });
        }
        buf.try_reserve_exact(required)
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use fgf::binary::{AES, Polynomial as BinaryPoly};
    use fgf::prime::Mersenne31;
    use fgf::{Elem, Field, FieldElem, FiniteField};
    use poly_ring::eval::EvaluationDomain;

    use super::*;
    use crate::interpolation::Multiplicity;

    type Gf8 = FiniteField<2, 8, BinaryPoly<{ AES }>>;

    fn gf8(v: u128) -> Elem<Gf8> {
        Elem::<Gf8>::from_index(v).expect("valid GF(2^8) element")
    }

    #[test]
    fn evaluate_candidates_into_handles_empty_single_and_generic_multiplicity_batch() {
        // Generic prime-field arbitrary domain (routes single via EvaluationDomain, >=2 via cached MultiplicityPlan).
        let pts: Vec<_> = (1_u32..=8).map(Elem::<Mersenne31>::from_raw).collect();
        let dom = EvaluationDomain::arbitrary(pts).expect("prime dom");
        let geom = PreparedGeometry::from_domain(dom).expect("geom");
        let mut geom_scratch = GeometryScratch::new();
        let mut eval_scratch = EvalScratch::new();

        // Empty candidates.
        evaluate_candidates_into(&geom, &mut geom_scratch, &[], 4, &mut eval_scratch)
            .expect("empty");
        assert_eq!(eval_scratch.evals.len(), 0);

        let m = |v: u32| Elem::<Mersenne31>::from_raw(v);
        let c0 = Polynomial::<Mersenne31>::from_coefficients(&[m(1), m(2), m(3)]).unwrap();
        let c1 = Polynomial::<Mersenne31>::from_coefficients(&[m(5), m(0), m(1), m(7)]).unwrap();
        let c2 = Polynomial::<Mersenne31>::zero();

        // Single candidate.
        evaluate_candidates_into(
            &geom,
            &mut geom_scratch,
            core::slice::from_ref(&c0),
            4,
            &mut eval_scratch,
        )
        .expect("single");
        assert_eq!(eval_scratch.evals.len(), 8);
        for (i, &pt) in geom.points().iter().enumerate() {
            assert_eq!(eval_scratch.evals[i], c0.evaluate(pt));
        }

        // Batched >= 2 candidates on generic EvaluationDomain -> MultiplicityPlan.
        let batch = [c0.clone(), c1.clone(), c2.clone()];
        evaluate_candidates_into(&geom, &mut geom_scratch, &batch, 4, &mut eval_scratch)
            .expect("batch");
        assert!(eval_scratch.mult_plan.is_some());
        assert_eq!(eval_scratch.evals.len(), 3 * 8);
        for (c, cand) in batch.iter().enumerate() {
            for (i, &pt) in geom.points().iter().enumerate() {
                assert_eq!(eval_scratch.evals[c * 8 + i], cand.evaluate(pt));
            }
        }

        // Reuse cached plan for smaller batch & smaller coefficient count, then grow max_coefficients.
        let c3 = Polynomial::<Mersenne31>::from_coefficients(&[m(1), m(2), m(3), m(4), m(5), m(6)])
            .unwrap();
        let bigger = [c0, c3];
        evaluate_candidates_into(&geom, &mut geom_scratch, &bigger, 6, &mut eval_scratch)
            .expect("grown batch");
        assert_eq!(eval_scratch.mult_max_coeffs, 6);
        assert_eq!(eval_scratch.evals.len(), 2 * 8);
        for (c, cand) in bigger.iter().enumerate() {
            for (i, &pt) in geom.points().iter().enumerate() {
                assert_eq!(eval_scratch.evals[c * 8 + i], cand.evaluate(pt));
            }
        }
    }

    #[test]
    fn score_hard_and_soft_dense_verify_rejections_uniform_rows_and_certification() {
        let mut scratch = EvalScratch::<Gf8>::new();
        let received = [gf8(1), gf8(2), gf8(3), gf8(4)];
        assert_eq!(
            score_hard_slice(&[gf8(1), gf8(9), gf8(3), gf8(0)], &received),
            2
        );

        // 4 coordinates in GF(2^8):
        // row 0: hard = 1 (ll=0.0), sym 2 has -1.5, others -4.0
        // row 1: uniform (all 0.0 -> hard = 0, not informative)
        // row 2: hard = 3 (ll=0.0), sym 9 = -inf
        // row 3: hard = 4 (ll=-0.0 -> treated as 0.0!), others -2.0
        let q = Gf8::ORDER as usize;
        let mut logs = alloc::vec![-4.0_f32; 4 * q];
        logs[1] = 0.0;
        logs[2] = -1.5;
        for v in &mut logs[q..2 * q] {
            *v = 0.0;
        }
        logs[2 * q + 3] = 0.0;
        logs[2 * q + 9] = f32::NEG_INFINITY;
        for v in &mut logs[3 * q..4 * q] {
            *v = -2.0;
        }
        logs[3 * q + 4] = -0.0;
        let qary = QaryView::<Gf8>::from_normalized(&logs).expect("valid qary");

        let entries = [
            Multiplicity {
                symbol: gf8(1),
                multiplicity: 2,
            },
            Multiplicity {
                symbol: gf8(2),
                multiplicity: 1,
            },
            Multiplicity {
                symbol: gf8(3),
                multiplicity: 3,
            },
            Multiplicity {
                symbol: gf8(4),
                multiplicity: 2,
            },
        ];
        let offsets = [0, 2, 2, 3, 4];
        let matrix = MatrixView::new_validated(&offsets, &entries, 10, 8);

        // Candidate hitting -inf at coord 2 is rejected.
        assert_eq!(
            score_soft_dense(
                &[gf8(1), gf8(5), gf8(9), gf8(4)],
                qary,
                matrix,
                5,
                true,
                &mut scratch,
            ),
            None
        );

        // Candidate [2, 5, 3, 4]:
        // - coord 0: ll = -1.5, mult = 1, differs from hard (1) -> dist +1
        // - coord 1: uniform row (ll=0.0, mult=0), sym 5 != hard 0 -> skipped when erase=true, +1 when erase=false
        // - coord 2: ll = 0.0, mult = 3, matches hard
        // - coord 3: ll = -0.0 (skipped!), mult = 2, matches hard
        // Total multiplicity_score = 1 + 0 + 3 + 2 = 6.
        let m_erased = score_soft_dense(
            &[gf8(2), gf8(5), gf8(3), gf8(4)],
            qary,
            matrix,
            5,
            true,
            &mut scratch,
        )
        .expect("valid soft metric");
        let mut expected_score = ExactScore::ZERO;
        expected_score.add_neg_log_f32(1.5);
        assert_eq!(
            m_erased,
            Metrics::Soft {
                distance: 1,
                multiplicity_score: 6,
                likelihood: expected_score,
                certified: true,
            }
        );

        // Boundary: multiplicity_score == weighted_degree (6 == 6) -> NOT certified!
        // Also uniform_policy_erase = false counts coord 1 mismatch (distance = 2).
        let m_assigned = score_soft_dense(
            &[gf8(2), gf8(5), gf8(3), gf8(4)],
            qary,
            matrix,
            6,
            false,
            &mut scratch,
        )
        .expect("valid soft metric");
        assert_eq!(
            m_assigned,
            Metrics::Soft {
                distance: 2,
                multiplicity_score: 6,
                likelihood: expected_score,
                certified: false,
            }
        );
    }

    #[test]
    fn evaluate_candidates_into_dispatches_binary_embedded_and_ntt_paths() {
        // Binary embedded-subspace path (n = 255 in GF(2^8)).
        let pts: Vec<_> = (1_u128..=255).map(gf8).collect();
        let dom = EvaluationDomain::arbitrary(pts).expect("rs 255");
        let geom = PreparedGeometry::from_binary_domain(dom).expect("binary geom");
        let mut geom_scratch = GeometryScratch::new();
        let mut eval_scratch = EvalScratch::new();

        let c0 = Polynomial::<Gf8>::from_coefficients(&[gf8(1), gf8(2), gf8(3)]).unwrap();
        let c1 = Polynomial::<Gf8>::from_coefficients(&[gf8(4), gf8(5)]).unwrap();
        evaluate_candidates_into(
            &geom,
            &mut geom_scratch,
            &[c0.clone(), c1.clone()],
            4,
            &mut eval_scratch,
        )
        .expect("embedded eval");
        assert!(eval_scratch.mult_plan.is_none());
        assert_eq!(eval_scratch.evals.len(), 2 * 255);
        for (i, &pt) in geom.points().iter().enumerate() {
            assert_eq!(eval_scratch.evals[i], c0.evaluate(pt));
            assert_eq!(eval_scratch.evals[255 + i], c1.evaluate(pt));
        }

        // NTT coset path.
        let plan = butterfly_fft::ntt::NttPlan::<fgf::prime::Goldilocks>::new(8);
        let shift = Elem::<fgf::prime::Goldilocks>::from_raw(3);
        let ntt_geom = PreparedGeometry::from_ntt(plan, shift).expect("ntt geom");
        let mut ntt_geom_scratch = GeometryScratch::new();
        let mut ntt_eval_scratch = EvalScratch::new();
        let g = |v: u64| Elem::<fgf::prime::Goldilocks>::from_raw(v);
        let n0 = Polynomial::from_coefficients(&[g(1), g(2), g(3)]).unwrap();
        let n1 = Polynomial::from_coefficients(&[g(9), g(8)]).unwrap();
        evaluate_candidates_into(
            &ntt_geom,
            &mut ntt_geom_scratch,
            &[n0.clone(), n1.clone()],
            4,
            &mut ntt_eval_scratch,
        )
        .expect("ntt eval");
        assert!(ntt_eval_scratch.mult_plan.is_none());
        assert_eq!(ntt_eval_scratch.evals.len(), 16);
        for (i, &pt) in ntt_geom.points().iter().enumerate() {
            assert_eq!(ntt_eval_scratch.evals[i], n0.evaluate(pt));
            assert_eq!(ntt_eval_scratch.evals[8 + i], n1.evaluate(pt));
        }
    }

    #[test]
    fn sparse_row_hard_decision_handles_background_and_impossible() {
        // Background(0.0) with all 0.0 explicit entries is uniform.
        let row_unif = [SparseSymbol {
            symbol: gf8(3),
            log_likelihood: 0.0,
        }];
        assert_eq!(
            sparse_row_hard_and_informative::<Gf8>(&row_unif, Omitted::Background(0.0)),
            (Some(gf8(0)), false)
        );
        assert_eq!(
            sparse_row_hard_and_informative::<Gf8>(&row_unif, Omitted::Background(-0.0)),
            (Some(gf8(0)), false)
        );

        // Background(-2.0) is informative (unlisted symbols have -2.0).
        assert_eq!(
            sparse_row_hard_and_informative::<Gf8>(&row_unif, Omitted::Background(-2.0)),
            (Some(gf8(3)), true)
        );

        // Background(0.0) where symbol 0 and 1 have negative log-likelihood: lowest 0.0 symbol is 2.
        let row_bg_zero = [
            SparseSymbol {
                symbol: gf8(0),
                log_likelihood: -1.0,
            },
            SparseSymbol {
                symbol: gf8(1),
                log_likelihood: f32::NEG_INFINITY,
            },
            SparseSymbol {
                symbol: gf8(4),
                log_likelihood: 0.0,
            },
        ];
        assert_eq!(
            sparse_row_hard_and_informative::<Gf8>(&row_bg_zero, Omitted::Background(0.0)),
            (Some(gf8(2)), true)
        );

        // Impossible omitted with tie at 0.0 picks lowest presentation index.
        let row_imp = [
            SparseSymbol {
                symbol: gf8(7),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: gf8(3),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: gf8(1),
                log_likelihood: -2.0,
            },
        ];
        assert_eq!(
            sparse_row_hard_and_informative::<Gf8>(&row_imp, Omitted::Impossible),
            (Some(gf8(3)), true)
        );
    }
}
