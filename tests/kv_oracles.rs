//! Soft-decision Kotter-Vardy multiplicity assignment oracles, sparse-vs-dense
//! equivalence, validation errors, ExactScore ULP ordering, certification, and limits.

use std::cmp::Ordering;

use butterfly_fft::ntt::NttPlan;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::error::Error;
use gs_engine::interpolation::{MatrixView, Multiplicity};
use gs_engine::kv::{
    self, Assignment, AssignmentReport, Budget, Config, Omitted, SparseSymbol, SparseView,
    UniformRowPolicy,
};
use gs_engine::list::{ExactScore, Metrics};
use gs_engine::params::Limits;
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;
use softmetric::qary::{QarySlab, QaryView};

type Gf8Small = FiniteField<2, 3, BinaryPoly<0x0B>>;
type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;
type Gf17 = FiniteField<17, 1>;

fn decompose_pos_f32(val: f32) -> (u128, i32) {
    let bits = val.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0 {
        (u128::from(frac), -149)
    } else {
        (u128::from((1_u32 << 23) | frac), exp - 150)
    }
}

fn cmp_shifted_u128(lhs: u128, lhs_exp: i32, rhs: u128, rhs_exp: i32) -> Ordering {
    if lhs == 0 && rhs == 0 {
        return Ordering::Equal;
    }
    let lhs_top = lhs_exp + (127 - lhs.leading_zeros() as i32);
    let rhs_top = rhs_exp + (127 - rhs.leading_zeros() as i32);
    match lhs_top.cmp(&rhs_top) {
        Ordering::Equal => {}
        ord => return ord,
    }
    let shift = lhs_exp - rhs_exp;
    if shift >= 0 {
        let s = u32::try_from(shift).unwrap();
        let l_norm = lhs << (128 - s.min(128)).min(lhs.leading_zeros());
        let _ = l_norm;
        if s >= 128 {
            Ordering::Greater
        } else if let Some(scaled) = lhs.checked_shl(s) {
            scaled.cmp(&rhs)
        } else {
            // Compare normalized MSBs directly.
            let lz = lhs.leading_zeros();
            let rz = rhs.leading_zeros();
            let la = lhs << lz;
            let rb = rhs << rz;
            la.cmp(&rb)
        }
    } else {
        let s = u32::try_from(-shift).unwrap();
        if s >= 128 {
            Ordering::Less
        } else if let Some(scaled) = rhs.checked_shl(s) {
            lhs.cmp(&scaled)
        } else {
            let lz = lhs.leading_zeros();
            let rz = rhs.leading_zeros();
            let la = lhs << lz;
            let rb = rhs << rz;
            la.cmp(&rb)
        }
    }
}

/// Compare two positive f32 ratios `(num_a / den_a)` vs `(num_b / den_b)` without float rounding.
fn cmp_prob_over_int(p_a: f32, d_a: usize, p_b: f32, d_b: usize) -> Ordering {
    let (ma, ea) = decompose_pos_f32(p_a);
    let (mb, eb) = decompose_pos_f32(p_b);
    let lhs = ma * u128::try_from(d_b).unwrap();
    let rhs = mb * u128::try_from(d_a).unwrap();
    cmp_shifted_u128(lhs, ea, rhs, eb)
}

#[derive(Clone, Debug)]
struct OracleEntry<F: FieldBuffer> {
    coord: usize,
    sym_idx: u128,
    symbol: Elem<F>,
    prob: f32,
    mult: usize,
}

fn collect_oracle_entries<F: FieldBuffer>(
    view: QaryView<'_, F>,
    config: Config,
) -> Result<Vec<OracleEntry<F>>, Error> {
    let rows = view.rows();
    let order = view.order();
    let mut probs = vec![0.0_f32; order];
    let mut out = Vec::new();
    let mut informative = 0usize;

    for coord in 0..rows {
        let row = view.row(coord).unwrap();
        #[allow(clippy::float_cmp)]
        let uniform = row.as_slice().iter().all(|&ll| ll == 0.0);
        if uniform && config.uniform_rows() == UniformRowPolicy::Erase {
            continue;
        }
        informative += 1;
        row.probabilities_into(&mut probs);

        let mut row_entries = Vec::new();
        for (sym_idx, &prob) in probs.iter().enumerate() {
            if prob > 0.0 {
                let s_u128 = u128::try_from(sym_idx).unwrap();
                row_entries.push(OracleEntry {
                    coord,
                    sym_idx: s_u128,
                    symbol: Elem::<F>::from_index(s_u128).unwrap(),
                    prob,
                    mult: 0,
                });
            }
        }
        if let Some(keep) = config.retained_symbols() {
            row_entries.sort_by(|a, b| {
                b.prob
                    .total_cmp(&a.prob)
                    .then_with(|| a.sym_idx.cmp(&b.sym_idx))
            });
            row_entries.truncate(keep);
        }
        out.extend(row_entries);
    }
    if informative == 0 && config.uniform_rows() == UniformRowPolicy::Erase {
        return Err(Error::NoInformation);
    }
    out.sort_by(|a, b| {
        a.coord
            .cmp(&b.coord)
            .then_with(|| a.sym_idx.cmp(&b.sym_idx))
    });
    Ok(out)
}

fn oracle_greedy<F: FieldBuffer>(
    entries: &mut [OracleEntry<F>],
    budget: Budget,
    limits: Limits,
) -> Result<(usize, usize), Error> {
    let max_m = limits.max_multiplicity();
    if max_m == 0 {
        return Ok((0, 0));
    }
    let mut sum = 0usize;
    let mut cost = 0usize;
    loop {
        let within_budget = |cand: &OracleEntry<F>| -> bool {
            if cand.mult >= max_m {
                return false;
            }
            match budget {
                Budget::Sum(target) => sum < target,
                Budget::Cost(target) => cost + cand.mult < target,
                other => panic!("unexpected budget: {other:?}"),
            }
        };

        let mut best: Option<usize> = None;
        for (idx, cand) in entries.iter().enumerate() {
            if !within_budget(cand) {
                continue;
            }
            let take = match best {
                None => true,
                Some(b_idx) => {
                    let b = &entries[b_idx];
                    cmp_prob_over_int(cand.prob, cand.mult + 1, b.prob, b.mult + 1)
                        .then_with(|| b.coord.cmp(&cand.coord))
                        .then_with(|| b.sym_idx.cmp(&cand.sym_idx))
                        == Ordering::Greater
                }
            };
            if take {
                best = Some(idx);
            }
        }
        let Some(idx) = best else {
            break;
        };
        let delta = entries[idx].mult + 1;
        if cost + delta > limits.max_constraints() {
            return Err(Error::ResourceLimit {
                resource: "constraints",
                required: cost + delta,
                limit: limits.max_constraints(),
            });
        }
        entries[idx].mult += 1;
        sum += 1;
        cost += delta;
    }
    Ok((sum, cost))
}

fn oracle_proportional<F: FieldBuffer>(
    entries: &mut [OracleEntry<F>],
    budget: Budget,
    limits: Limits,
    fill: bool,
) -> Result<(usize, usize), Error> {
    let max_m = limits.max_multiplicity();
    if max_m == 0 || entries.is_empty() {
        return Ok((0, 0));
    }

    // Naive breakpoint enumeration: sort all `(m / prob_i)` ratios across `(i, 1..=max_m)`.
    let mut jumps: Vec<(usize, usize)> = Vec::new();
    for (idx, _e) in entries.iter().enumerate() {
        for m in 1..=max_m {
            jumps.push((idx, m));
        }
    }
    // Sort ascending by breakpoint value `(m / prob) == 1 / (prob / m)`, so larger `prob / m` first.
    jumps.sort_by(|&(ia, ma), &(ib, mb)| {
        cmp_prob_over_int(entries[ib].prob, mb, entries[ia].prob, ma)
            .then_with(|| entries[ia].coord.cmp(&entries[ib].coord))
            .then_with(|| entries[ia].sym_idx.cmp(&entries[ib].sym_idx))
            .then_with(|| ma.cmp(&mb))
    });

    // Apply all strictly positive plateaus that fit within budget.
    let mut cursor = 0usize;
    let mut sum = 0usize;
    let mut cost = 0usize;
    while cursor < jumps.len() {
        let (i0, m0) = jumps[cursor];
        let mut group_end = cursor + 1;
        while group_end < jumps.len() {
            let (ig, mg) = jumps[group_end];
            if cmp_prob_over_int(entries[i0].prob, m0, entries[ig].prob, mg) == Ordering::Equal {
                group_end += 1;
            } else {
                break;
            }
        }

        // Marginal cost if all entries in [cursor..group_end] advance from m - 1 to m.
        let mut group_delta_sum = 0usize;
        let mut group_delta_cost = 0usize;
        for &(idx, m) in &jumps[cursor..group_end] {
            if entries[idx].mult < m {
                group_delta_sum += 1;
                group_delta_cost += m;
            }
        }
        let fits_whole_group = match budget {
            Budget::Sum(target) => sum + group_delta_sum <= target,
            Budget::Cost(target) => cost + group_delta_cost <= target,
            other => panic!("unexpected budget: {other:?}"),
        };
        if fits_whole_group {
            if cost + group_delta_cost > limits.max_constraints() {
                return Err(Error::ResourceLimit {
                    resource: "constraints",
                    required: cost + group_delta_cost,
                    limit: limits.max_constraints(),
                });
            }
            for &(idx, m) in &jumps[cursor..group_end] {
                if entries[idx].mult < m {
                    entries[idx].mult = m;
                }
            }
            sum += group_delta_sum;
            cost += group_delta_cost;
            cursor = group_end;
        } else {
            // Final tied breakpoint: admit ties in ascending `(coord, sym_idx)` order.
            for &(idx, m) in &jumps[cursor..group_end] {
                if entries[idx].mult >= m {
                    continue;
                }
                let ok = match budget {
                    Budget::Sum(target) => sum < target,
                    Budget::Cost(target) => cost + m <= target,
                    other => panic!("unexpected budget: {other:?}"),
                };
                if ok {
                    if cost + m > limits.max_constraints() {
                        return Err(Error::ResourceLimit {
                            resource: "constraints",
                            required: cost + m,
                            limit: limits.max_constraints(),
                        });
                    }
                    entries[idx].mult = m;
                    sum += 1;
                    cost += m;
                }
            }
            break;
        }
    }

    if fill {
        let remaining_budget = match budget {
            Budget::Sum(target) => Budget::Sum(target - sum),
            Budget::Cost(target) => Budget::Cost(target - cost),
            other => panic!("unexpected budget: {other:?}"),
        };
        let (add_s, add_c) = match remaining_budget {
            Budget::Sum(0) | Budget::Cost(0) => (0, 0),
            _ => {
                // Run greedy starting from existing multiplicities and existing totals.
                let mut f_sum = sum;
                let mut f_cost = cost;
                loop {
                    let mut best: Option<usize> = None;
                    for (idx, cand) in entries.iter().enumerate() {
                        if cand.mult >= max_m {
                            continue;
                        }
                        let ok = match budget {
                            Budget::Sum(target) => f_sum < target,
                            Budget::Cost(target) => f_cost + cand.mult < target,
                            other => panic!("unexpected budget: {other:?}"),
                        };
                        if !ok {
                            continue;
                        }
                        let take = match best {
                            None => true,
                            Some(b_idx) => {
                                let b = &entries[b_idx];
                                cmp_prob_over_int(cand.prob, cand.mult + 1, b.prob, b.mult + 1)
                                    .then_with(|| b.coord.cmp(&cand.coord))
                                    .then_with(|| b.sym_idx.cmp(&cand.sym_idx))
                                    == Ordering::Greater
                            }
                        };
                        if take {
                            best = Some(idx);
                        }
                    }
                    let Some(idx) = best else {
                        break;
                    };
                    let delta = entries[idx].mult + 1;
                    if f_cost + delta > limits.max_constraints() {
                        return Err(Error::ResourceLimit {
                            resource: "constraints",
                            required: f_cost + delta,
                            limit: limits.max_constraints(),
                        });
                    }
                    entries[idx].mult += 1;
                    f_sum += 1;
                    f_cost += delta;
                }
                (f_sum - sum, f_cost - cost)
            }
        };
        sum += add_s;
        cost += add_c;
    }

    Ok((sum, cost))
}

#[derive(Clone, Copy, Debug)]
struct ExpectedStats {
    cost: usize,
    sum: usize,
    nonzero_entries: usize,
    active_rows: usize,
    maximum_multiplicity: usize,
}

type OracleRows<F> = Vec<(usize, Vec<Multiplicity<F>>)>;

fn run_naive_assignment_oracle<F: FieldBuffer>(
    view: QaryView<'_, F>,
    config: Config,
    limits: Limits,
) -> Result<(OracleRows<F>, ExpectedStats), Error> {
    let rows = view.rows();
    let mut entries = collect_oracle_entries(view, config)?;
    let (sum, cost) = if matches!(config.budget(), Budget::Sum(0) | Budget::Cost(0)) {
        entries.clear();
        (0usize, 0usize)
    } else {
        match config.assignment() {
            Assignment::Greedy => oracle_greedy(&mut entries, config.budget(), limits)?,
            Assignment::Proportional => {
                oracle_proportional(&mut entries, config.budget(), limits, false)?
            }
            Assignment::ProportionalFill => {
                oracle_proportional(&mut entries, config.budget(), limits, true)?
            }
            other => panic!("unexpected assignment rule: {other:?}"),
        }
    };

    if cost > limits.max_constraints() {
        return Err(Error::ResourceLimit {
            resource: "constraints",
            required: cost,
            limit: limits.max_constraints(),
        });
    }
    match config.budget() {
        Budget::Sum(req) if req > 0 && sum < req => {
            return Err(Error::UnsatisfiedAssignmentBudget {
                requested: req,
                assigned: sum,
            });
        }
        Budget::Cost(req) if req > 0 && cost == 0 => {
            return Err(Error::UnsatisfiedAssignmentBudget {
                requested: req,
                assigned: 0,
            });
        }
        _ => {}
    }

    let mut by_row: Vec<Vec<Multiplicity<F>>> = (0..rows).map(|_| Vec::new()).collect();
    let mut nonzero = 0usize;
    let mut max_mult = 0usize;
    for e in entries {
        if e.mult > 0 {
            nonzero += 1;
            max_mult = max_mult.max(e.mult);
            by_row[e.coord].push(Multiplicity {
                symbol: e.symbol,
                multiplicity: e.mult,
            });
        }
    }
    let active_rows = by_row.iter().filter(|r| !r.is_empty()).count();
    let structured: Vec<_> = by_row.into_iter().enumerate().collect();
    let stats = ExpectedStats {
        cost,
        sum,
        nonzero_entries: nonzero,
        active_rows,
        maximum_multiplicity: max_mult,
    };
    Ok((structured, stats))
}

fn snapshot_matrix<F: FieldBuffer>(view: MatrixView<'_, F>) -> Vec<Vec<(Elem<F>, usize)>> {
    (0..view.rows())
        .map(|r| {
            view.row(r)
                .unwrap()
                .iter()
                .map(|m| (m.symbol, m.multiplicity))
                .collect()
        })
        .collect()
}

fn assert_matrix_matches_oracle<F: FieldBuffer>(
    mat: MatrixView<'_, F>,
    rep: AssignmentReport,
    oracle: &(OracleRows<F>, ExpectedStats),
) {
    let (rows, stats) = oracle;
    assert_eq!(mat.rows(), rows.len());
    for (coord, expected_row) in rows {
        let got_row: Vec<_> = mat
            .row(*coord)
            .unwrap()
            .iter()
            .map(|m| (m.symbol, m.multiplicity))
            .collect();
        let exp_row: Vec<_> = expected_row
            .iter()
            .map(|m| (m.symbol, m.multiplicity))
            .collect();
        assert_eq!(got_row, exp_row, "row {coord} mismatch");
    }
    assert_eq!(rep.cost(), stats.cost);
    assert_eq!(rep.sum(), stats.sum);
    assert_eq!(rep.nonzero_entries(), stats.nonzero_entries);
    assert_eq!(rep.active_rows(), stats.active_rows);
    assert_eq!(rep.maximum_multiplicity(), stats.maximum_multiplicity);
}

#[test]
fn kv_assignment_naive_oracle_and_dense_sparse_equivalence() {
    let limits = Limits::new(6, 12, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let pts: Vec<_> = (0..8u8).map(Elem::<Gf8Small>::from_raw).collect();
    let domain = EvaluationDomain::arbitrary(pts).unwrap();

    // Mix sharp rows, tied multi-symbol rows, uniform rows, impossible entries, and omitted background.
    // Row 0: clear peak (sym 2: 0.0, bg: -4.0)
    // Row 1: exact tie between sym 1 and sym 3 at 0.0, sym 5 at -1.2, rest impossible
    // Row 2: uniform all-0.0 row (tests UniformRowPolicy::{Erase, Assign})
    // Row 3: binary-like split (sym 0: 0.0, sym 4: -0.25, bg: -3.5)
    // Row 4: background=0.0 uniform except one impossible (-inf) entry -> NOT uniform!
    // Row 5..7: varied peak + background
    let mut dense_ll = vec![0.0_f32; 8 * 8];
    let mut sp_offsets = vec![0usize];
    let mut sp_entries = Vec::new();
    let mut sp_omitted = Vec::new();

    for coord in 0..8usize {
        let row_ll = &mut dense_ll[coord * 8..(coord + 1) * 8];
        match coord {
            0 => {
                row_ll.fill(-4.0);
                row_ll[2] = 0.0;
                sp_entries.push(SparseSymbol {
                    symbol: Elem::<Gf8Small>::from_raw(2),
                    log_likelihood: 0.0,
                });
                sp_omitted.push(Omitted::Background(-4.0));
            }
            1 => {
                row_ll.fill(f32::NEG_INFINITY);
                row_ll[1] = 0.0;
                row_ll[3] = 0.0;
                row_ll[5] = -1.2;
                sp_entries.push(SparseSymbol {
                    symbol: Elem::<Gf8Small>::from_raw(1),
                    log_likelihood: 0.0,
                });
                sp_entries.push(SparseSymbol {
                    symbol: Elem::<Gf8Small>::from_raw(3),
                    log_likelihood: 0.0,
                });
                sp_entries.push(SparseSymbol {
                    symbol: Elem::<Gf8Small>::from_raw(5),
                    log_likelihood: -1.2,
                });
                sp_omitted.push(Omitted::Impossible);
            }
            2 => {
                row_ll.fill(0.0);
                sp_omitted.push(Omitted::Background(0.0));
            }
            3 => {
                row_ll.fill(-3.5);
                row_ll[0] = 0.0;
                row_ll[4] = -0.25;
                sp_entries.push(SparseSymbol {
                    symbol: Elem::<Gf8Small>::from_raw(0),
                    log_likelihood: 0.0,
                });
                sp_entries.push(SparseSymbol {
                    symbol: Elem::<Gf8Small>::from_raw(4),
                    log_likelihood: -0.25,
                });
                sp_omitted.push(Omitted::Background(-3.5));
            }
            4 => {
                row_ll.fill(0.0);
                row_ll[7] = f32::NEG_INFINITY;
                sp_entries.push(SparseSymbol {
                    symbol: Elem::<Gf8Small>::from_raw(7),
                    log_likelihood: f32::NEG_INFINITY,
                });
                sp_omitted.push(Omitted::Background(0.0));
            }
            _ => {
                let peak = (coord * 3 + 1) % 8;
                let alt = (peak + 2) % 8;
                row_ll.fill(-5.0);
                row_ll[peak] = 0.0;
                row_ll[alt] = -0.6;
                let mut pair = [
                    SparseSymbol {
                        symbol: Elem::<Gf8Small>::from_raw(peak as u8),
                        log_likelihood: 0.0,
                    },
                    SparseSymbol {
                        symbol: Elem::<Gf8Small>::from_raw(alt as u8),
                        log_likelihood: -0.6,
                    },
                ];
                pair.sort_by_key(|s| s.symbol.to_index());
                sp_entries.extend_from_slice(&pair);
                sp_omitted.push(Omitted::Background(-5.0));
            }
        }
        sp_offsets.push(sp_entries.len());
    }

    let slab = QarySlab::<Gf8Small>::from_log_likelihoods(&dense_ll).unwrap();
    let sparse = SparseView::new(&sp_offsets, &sp_entries, &sp_omitted).unwrap();

    for rule in [
        Assignment::Greedy,
        Assignment::Proportional,
        Assignment::ProportionalFill,
    ] {
        for budget in [Budget::Sum(16), Budget::Cost(28), Budget::Cost(0)] {
            for uniform_policy in [UniformRowPolicy::Erase, UniformRowPolicy::Assign] {
                for retained in [None, Some(2)] {
                    let mut cfg = Config::new(3, budget, rule).with_uniform_rows(uniform_policy);
                    if let Some(cap) = retained {
                        cfg = cfg.with_retained_symbols(cap);
                    }
                    assert_eq!(cfg.dimension(), 3);
                    assert_eq!(cfg.budget(), budget);
                    assert_eq!(cfg.assignment(), rule);
                    assert_eq!(cfg.uniform_rows(), uniform_policy);
                    assert_eq!(cfg.retained_symbols(), retained);

                    let dec = kv::Decoder::new(domain.clone(), cfg, limits).unwrap();
                    assert_eq!(dec.config(), cfg);
                    assert_eq!(dec.points(), domain.points());

                    let mut ws = dec.workspace().unwrap();
                    let mut mat_dense = dec.multiplicity_matrix().unwrap();
                    let mut mat_sparse = dec.multiplicity_matrix().unwrap();

                    let rep_d = dec
                        .assign_into(slab.as_view(), &mut ws, &mut mat_dense)
                        .unwrap();
                    let rep_s = dec
                        .assign_sparse_into(sparse, &mut ws, &mut mat_sparse)
                        .unwrap();

                    assert_eq!(rep_d, rep_s);
                    assert_eq!(
                        snapshot_matrix(mat_dense.as_view()),
                        snapshot_matrix(mat_sparse.as_view())
                    );

                    let oracle = run_naive_assignment_oracle(slab.as_view(), cfg, limits).unwrap();
                    assert_matrix_matches_oracle(mat_dense.as_view(), rep_d, &oracle);

                    if !matches!(budget, Budget::Cost(0)) {
                        let mut list_d = dec.candidate_list().unwrap();
                        let mut list_s = dec.candidate_list().unwrap();
                        let d_rep = dec
                            .decode_into(slab.as_view(), &mut ws, &mut list_d)
                            .unwrap();
                        let s_rep = dec
                            .decode_sparse_into(sparse, &mut ws, &mut list_s)
                            .unwrap();
                        assert_eq!(d_rep, s_rep);
                        assert_eq!(
                            list_d
                                .iter()
                                .map(|c| (c.polynomial().clone(), c.metrics()))
                                .collect::<Vec<_>>(),
                            list_s
                                .iter()
                                .map(|c| (c.polynomial().clone(), c.metrics()))
                                .collect::<Vec<_>>(),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn sparse_view_huge_goldilocks_avoids_field_order_iteration() {
    // Field order ~ 2^64: O(|F|) background enumeration would hang or OOM immediately.
    let limits = Limits::new(4, 8, 512, 500_000, 1_000_000, 10_000, 16);
    let plan = NttPlan::<Goldilocks>::new(8);
    let shift = Elem::<Goldilocks>::from_raw(5);
    let cfg = Config::new(3, Budget::Cost(24), Assignment::ProportionalFill)
        .with_retained_symbols(3)
        .with_uniform_rows(UniformRowPolicy::Assign);
    let dec = kv::Decoder::new_ntt(plan, shift, cfg, limits).unwrap();

    let msg = Polynomial::from_coefficients(&[
        Elem::<Goldilocks>::from_raw(77),
        Elem::<Goldilocks>::from_raw(888),
        Elem::<Goldilocks>::from_raw(9999),
    ])
    .unwrap();
    let cw: Vec<_> = dec.points().iter().map(|&x| msg.evaluate(x)).collect();

    // Test both Omitted::Background(-4.0) (positive background weight across 2^64-2 omitted symbols!)
    // and Omitted::Impossible without materializing O(|F|).
    let mut offsets = vec![0usize];
    let mut entries = Vec::new();
    let mut omitted = Vec::new();
    for (i, &sym) in cw.iter().enumerate() {
        let wrong = sym.add(Elem::<Goldilocks>::from_raw(1));
        if i == 0 || i == 4 {
            // Two soft uncertain positions with Background(-10.0)
            let mut row = [
                SparseSymbol {
                    symbol: sym,
                    log_likelihood: -0.2,
                },
                SparseSymbol {
                    symbol: wrong,
                    log_likelihood: 0.0,
                },
            ];
            row.sort_by_key(|s| s.symbol.to_index());
            entries.extend_from_slice(&row);
            omitted.push(Omitted::Background(-10.0));
        } else if i == 2 {
            // Background = -2.5 (small enough to verify lazy background group works on Goldilocks)
            entries.push(SparseSymbol {
                symbol: sym,
                log_likelihood: 0.0,
            });
            omitted.push(Omitted::Background(-2.5));
        } else {
            entries.push(SparseSymbol {
                symbol: sym,
                log_likelihood: 0.0,
            });
            omitted.push(Omitted::Impossible);
        }
        offsets.push(entries.len());
    }

    let sp = SparseView::new(&offsets, &entries, &omitted).unwrap();
    assert_eq!(sp.rows(), 8);
    assert_eq!(sp.omitted(0), Some(Omitted::Background(-10.0)));
    assert_eq!(sp.omitted(8), None);
    assert!(sp.row(8).is_none());
    assert_eq!(sp.log_likelihood(2, cw[2]), Some(0.0));
    assert_eq!(
        sp.log_likelihood(2, Elem::<Goldilocks>::from_raw(123456)),
        Some(-2.5)
    );
    assert_eq!(
        sp.log_likelihood(1, cw[1].add(Elem::<Goldilocks>::ONE)),
        Some(f32::NEG_INFINITY)
    );
    assert_eq!(sp.log_likelihood(8, cw[0]), None);

    let mut ws = dec.workspace().unwrap();
    let mut mat = dec.multiplicity_matrix().unwrap();
    let mut list = dec.candidate_list().unwrap();
    let a_rep = dec.assign_sparse_into(sp, &mut ws, &mut mat).unwrap();
    assert!(a_rep.cost() <= 24);
    let d_rep = dec.decode_sparse_into(sp, &mut ws, &mut list).unwrap();
    assert_eq!(d_rep.candidates(), 1);
    assert_eq!(list.get(0).unwrap().polynomial(), &msg);
}

#[test]
fn exact_score_ulp_precision_impossible_rejection_and_certification_boundary() {
    // 1. ExactScore 6-limb ordering distinguishes single 2^-149 ULP even alongside huge loss.
    let mut a = ExactScore::default();
    let mut b = ExactScore::default();
    // Large coordinate drop plus tiny 2^-149 subnormal difference.
    let tiny = f32::from_bits(1); // 2^-149
    let big = 100.0_f32;
    let pts: Vec<_> = (1..=4u32).map(Elem::<Mersenne31>::from_raw).collect();
    let dom = EvaluationDomain::arbitrary(pts).unwrap();
    let limits = Limits::new(6, 6, 256, 200_000, 400_000, 10_000, 16);
    let dec = kv::Decoder::new(
        dom,
        Config::new(2, Budget::Cost(8), Assignment::Greedy),
        limits,
    )
    .unwrap();

    // Build SparseView on n=4 M31 differing only by 2^-149 between msg_best=1 and msg_worse=2.
    let msg_best = Polynomial::from_coefficients(&[
        Elem::<Mersenne31>::from_raw(1),
        Elem::<Mersenne31>::from_raw(0),
    ])
    .unwrap();
    let msg_worse = Polynomial::from_coefficients(&[
        Elem::<Mersenne31>::from_raw(2),
        Elem::<Mersenne31>::from_raw(0),
    ])
    .unwrap();
    let _ = (&mut a, &mut b, big);
    let sp_entries = [
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(1),
            log_likelihood: -big,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(2),
            log_likelihood: -big,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(10),
            log_likelihood: 0.0,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(1),
            log_likelihood: 0.0,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(2),
            log_likelihood: -tiny,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(1),
            log_likelihood: 0.0,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(2),
            log_likelihood: 0.0,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(1),
            log_likelihood: 0.0,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(2),
            log_likelihood: 0.0,
        },
    ];
    let sp_offsets = [0, 3, 5, 7, 9];
    let sp_omitted = [Omitted::Impossible; 4];
    let sp = SparseView::new(&sp_offsets, &sp_entries, &sp_omitted).unwrap();

    // Give identical multiplicities (m=1) to both candidates at all 4 coordinates (cost = 8).
    let mut m_entries = Vec::new();
    for _ in 0..4 {
        m_entries.push(Multiplicity {
            symbol: Elem::<Mersenne31>::from_raw(1),
            multiplicity: 1,
        });
        m_entries.push(Multiplicity {
            symbol: Elem::<Mersenne31>::from_raw(2),
            multiplicity: 1,
        });
    }
    let m_offsets = [0, 2, 4, 6, 8];
    let m_view = MatrixView::new(&m_offsets, &m_entries).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut list = dec.candidate_list().unwrap();
    let rep = dec
        .decode_sparse_matrix_into(m_view, sp, &mut ws, &mut list)
        .unwrap();
    assert_eq!(rep.candidates(), 2);
    assert_eq!(list.get(0).unwrap().polynomial(), &msg_best);
    assert_eq!(list.get(1).unwrap().polynomial(), &msg_worse);

    let (ll_best, ll_worse) = match (
        list.get(0).unwrap().metrics(),
        list.get(1).unwrap().metrics(),
    ) {
        (Metrics::Soft { likelihood: l0, .. }, Metrics::Soft { likelihood: l1, .. }) => (l0, l1),
        _ => panic!("expected soft metrics"),
    };
    assert!(ll_best > ll_worse);
    // In f64, `-100.0 - 2^-149` rounds to `-100.0`, yet ExactScore distinguishes them cleanly!
    assert_eq!(ll_best.as_f64(), -100.0);
    assert_eq!(ll_worse.as_f64(), -100.0);

    // 2. Zero-likelihood / -inf candidate rejection even when interpolated in matrix.
    // Make symbol 2 Impossible at coord 3, keep multiplicity on symbol 1 at coord 3 and 1,2 at coords 0,1,2.
    let sp_imp_entries = [
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(1),
            log_likelihood: 0.0,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(2),
            log_likelihood: -0.1,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(1),
            log_likelihood: 0.0,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(2),
            log_likelihood: -0.1,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(1),
            log_likelihood: 0.0,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(2),
            log_likelihood: -0.1,
        },
        SparseSymbol {
            symbol: Elem::<Mersenne31>::from_raw(1),
            log_likelihood: 0.0,
        },
    ];
    let sp_imp_offsets = [0, 2, 4, 6, 7];
    let sp_imp = SparseView::new(&sp_imp_offsets, &sp_imp_entries, &sp_omitted).unwrap();
    let rep_imp = dec
        .decode_sparse_matrix_into(m_view, sp_imp, &mut ws, &mut list)
        .unwrap();
    // msg_worse evaluates to 2 at coord 2 (Impossible) -> MUST be rejected!
    assert_eq!(rep_imp.candidates(), 1);
    assert_eq!(list.get(0).unwrap().polynomial(), &msg_best);

    // 3. Certified boundary: `certified == (multiplicity_score > weighted_degree)`.
    // Construct n=6, k=3 (y_weight=2) over GF(17) with msg = const 1.
    let gf17_pts: Vec<_> = (1..=6u64).map(Elem::<Gf17>::from_raw).collect();
    let dom17 = EvaluationDomain::arbitrary(gf17_pts).unwrap();
    let dec17 = kv::Decoder::new(
        dom17,
        Config::new(3, Budget::Sum(6), Assignment::Greedy),
        limits,
    )
    .unwrap();
    let dense_17 = {
        let mut ll = vec![-10.0_f32; 6 * 17];
        for i in 0..6 {
            ll[i * 17 + 1] = 0.0;
        }
        QarySlab::<Gf17>::from_log_likelihoods(&ll).unwrap()
    };
    let s1 = Elem::<Gf17>::from_raw(1);
    // 4 active rows with m=1 -> cost=4 -> for_cost(y_weight=2, 4, 6):
    // D=3 gives (4 + 2) = 6 > 4 (l=1). wait: D=2 gives 3 + 1 = 4 <= 4! So D = 3, weighted_degree = 3!
    // Put m=1 on only 3 coords -> cost=3 -> D=2 (3 + 1 = 4 > 3), multiplicity_score = 3 > 2 -> wait:
    // Put m=1 on 3 coords with cost=4 (say two entries at coord 3? No, put m=1 on 4 coords -> weighted_degree=3, and make score=4?
    // Try: 4 coords for msg=1 with m=1 (score=4) PLUS 1 distractor symbol at coord 4 with m=1 -> total cost = 5!
    // At cost=5, y_weight=2: D=3 gives (4+2)=6 > 5 -> bounds weighted_degree=3, actual weighted_degree <= 3.
    // Wait: to get multiplicity_score == actual weighted_degree: put m=1 on coords 0,1 (score=2), plus distractors so total cost = 3 -> actual D = 2 -> score == D == 2 (`certified == false`)!
    let mut ws17 = dec17.workspace().unwrap();
    let mut list17 = dec17.candidate_list().unwrap();
    let m_bound_entries = vec![
        Multiplicity {
            symbol: s1,
            multiplicity: 1,
        },
        Multiplicity {
            symbol: s1,
            multiplicity: 1,
        },
        Multiplicity {
            symbol: Elem::<Gf17>::from_raw(5),
            multiplicity: 1,
        },
    ];
    // Wait: coords 0,1 give (X - 1)*(X - 2) -> score for s1 is 2, wait at cost 3, Y - 1 vanishing on (1,1),(2,1),(3,5) needs (1, y_weight=2) D=2 -> wait Q(X, Y) = c0 + c1*X + c2*X^2 + d0*Y has 4 monomials > 3 -> actual weighted_degree = 2!
    let m_bound_offsets = [0, 1, 2, 3, 3, 3, 3];
    let m_bound = MatrixView::new(&m_bound_offsets, &m_bound_entries).unwrap();
    // Wait: Q(X, Y) is constant Y^1 - ... wait if (1,1),(2,1),(3,5) have D=2, c0 + c1 X + c2 X^2 + d0 Y = 0 at (1,1),(2,1),(3,5):
    // Since y(1)=1, y(2)=1, y(3)=5, Y=1 takes X=1,2 (deg 2) -> Q = c*(X-1)(X-2) + 0*Y has D=2 and is zero on X=1,2, wait not zero on X=3 unless Y coeff nonzero -> actual weighted_degree == 2!
    // Let's also check score == weighted_degree vs score > weighted_degree using the reported weighted_degree directly!
    let rep_uncert = dec17
        .decode_matrix_into(m_bound, dense_17.as_view(), &mut ws17, &mut list17)
        .unwrap();
    assert_eq!(rep_uncert.weighted_degree(), 2);
    let cand_msg1 = list17
        .iter()
        .find(|c| c.polynomial() == &Polynomial::from_coefficients(&[s1]).unwrap());
    if let Some(c) = cand_msg1 {
        match c.metrics() {
            Metrics::Soft {
                multiplicity_score,
                certified,
                distance,
                ..
            } => {
                assert_eq!(multiplicity_score, 2);
                assert_eq!(distance, 0);
                assert!(!certified);
            }
            other => panic!("unexpected metric: {other:?}"),
        }
        assert_eq!(rep_uncert.certified_candidates(), 0);
    }

    // Now certify with 4 clean coords (cost = 4, weighted_degree <= 3, multiplicity_score = 4 > weighted_degree)!
    let m_cert_entries = vec![
        Multiplicity {
            symbol: s1,
            multiplicity: 1,
        };
        4
    ];
    let m_cert_offsets = [0, 1, 2, 3, 4, 4, 4];
    let m_cert = MatrixView::new(&m_cert_offsets, &m_cert_entries).unwrap();
    let rep_cert = dec17
        .decode_matrix_into(m_cert, dense_17.as_view(), &mut ws17, &mut list17)
        .unwrap();
    assert_eq!(rep_cert.certified_candidates(), 1);
    assert_eq!(rep_cert.candidates(), 1);
    assert!(rep_cert.roots_examined() >= 1);
    assert_eq!(rep_cert.assignment().sum(), 4);
    assert!(rep_cert.bounds().weighted_degree() >= rep_cert.weighted_degree());
    assert!(matches!(
        list17.get(0).unwrap().metrics(),
        Metrics::Soft {
            certified: true,
            multiplicity_score: 4,
            ..
        }
    ));
}

#[test]
fn sparse_validation_and_kv_error_branches_and_transactionality() {
    let limits = Limits::new(6, 8, 4096, 1_000_000, 4_000_000, 10_000, 16);
    let pts: Vec<_> = (0..8u8).map(Elem::<Gf8Small>::from_raw).collect();
    let dom = EvaluationDomain::arbitrary(pts).unwrap();
    let s0 = Elem::<Gf8Small>::from_raw(0);
    let s1 = Elem::<Gf8Small>::from_raw(1);

    // SparseView error branches
    assert_eq!(
        SparseView::new(
            &[0, 2],
            &[
                SparseSymbol {
                    symbol: s0,
                    log_likelihood: 0.0
                },
                SparseSymbol {
                    symbol: s0,
                    log_likelihood: -1.0
                },
            ],
            &[Omitted::Impossible],
        )
        .unwrap_err(),
        Error::DuplicateSymbol { coordinate: 0 }
    );
    for bad in [f32::NAN, f32::INFINITY, 0.01, -0.5] {
        // Note: -0.5 fails normalization because row max < 0.0!
        assert_eq!(
            SparseView::new(
                &[0, 1],
                &[SparseSymbol {
                    symbol: s0,
                    log_likelihood: bad
                }],
                &[Omitted::Impossible],
            )
            .unwrap_err(),
            Error::InvalidReliability { coordinate: 0 }
        );
    }
    for bad_bg in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.1] {
        assert_eq!(
            SparseView::new(
                &[0, 1],
                &[SparseSymbol {
                    symbol: s0,
                    log_likelihood: 0.0
                }],
                &[Omitted::Background(bad_bg)],
            )
            .unwrap_err(),
            Error::InvalidReliability { coordinate: 0 }
        );
    }
    assert_eq!(
        SparseView::<Gf8Small>::new(&[0, 0], &[], &[Omitted::Impossible]).unwrap_err(),
        Error::ImpossibleRow { coordinate: 0 }
    );
    assert_eq!(
        SparseView::new(
            &[0, 1],
            &[SparseSymbol {
                symbol: s0,
                log_likelihood: f32::NEG_INFINITY
            }],
            &[Omitted::Impossible],
        )
        .unwrap_err(),
        Error::ImpossibleRow { coordinate: 0 }
    );

    // Transactional preservation + Error::{NoInformation, UnsatisfiedAssignmentBudget, ResourceLimit}
    let dec = kv::Decoder::new(
        dom.clone(),
        Config::new(3, Budget::Cost(20), Assignment::Greedy),
        limits,
    )
    .unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut mat = dec.multiplicity_matrix().unwrap();
    let mut list = dec.candidate_list().unwrap();

    // Seed valid state first.
    let valid_ll = {
        let mut ll = vec![-8.0_f32; 8 * 8];
        for i in 0..8 {
            ll[i * 8 + 3] = 0.0;
        }
        QarySlab::<Gf8Small>::from_log_likelihoods(&ll).unwrap()
    };
    dec.assign_into(valid_ll.as_view(), &mut ws, &mut mat)
        .unwrap();
    let saved_mat = snapshot_matrix(mat.as_view());
    dec.decode_into(valid_ll.as_view(), &mut ws, &mut list)
        .unwrap();
    let saved_cand = list.get(0).unwrap().polynomial().clone();

    // Uniform all-0.0 slab under UniformRowPolicy::Erase -> NoInformation, preserving mat & list.
    let uniform_slab = QarySlab::<Gf8Small>::from_log_likelihoods(&vec![0.0_f32; 64]).unwrap();
    assert_eq!(
        dec.assign_into(uniform_slab.as_view(), &mut ws, &mut mat)
            .unwrap_err(),
        Error::NoInformation
    );
    assert_eq!(snapshot_matrix(mat.as_view()), saved_mat);
    assert_eq!(
        dec.decode_into(uniform_slab.as_view(), &mut ws, &mut list)
            .unwrap_err(),
        Error::NoInformation
    );
    assert_eq!(list.get(0).unwrap().polynomial(), &saved_cand);

    // UnsatisfiedAssignmentBudget on Sum & Cost(1) when greedy min step > 1 or Sum exceeds capacity.
    let impossible_sum_dec = kv::Decoder::new(
        dom.clone(),
        Config::new(3, Budget::Sum(999), Assignment::Greedy),
        limits,
    )
    .unwrap();
    assert!(matches!(
        impossible_sum_dec.decode_into(valid_ll.as_view(), &mut ws, &mut list),
        Err(Error::UnsatisfiedAssignmentBudget { requested: 999, .. })
    ));
    assert_eq!(list.get(0).unwrap().polynomial(), &saved_cand);

    // ResourceLimit: max_y_degree == 0 on decode_matrix_into preserves list.
    let tight_y_limits = Limits::new(6, 0, 4096, 1_000_000, 4_000_000, 10_000, 16);
    let tight_dec = kv::Decoder::new(
        dom.clone(),
        Config::new(3, Budget::Cost(20), Assignment::Greedy),
        tight_y_limits,
    )
    .unwrap();
    let sp_entries = vec![
        SparseSymbol {
            symbol: s1,
            log_likelihood: 0.0
        };
        8
    ];
    let sp_offsets: Vec<usize> = (0..=8).collect();
    let sp_omitted = [Omitted::Background(-5.0); 8];
    let sp_valid = SparseView::new(&sp_offsets, &sp_entries, &sp_omitted).unwrap();
    assert_eq!(
        tight_dec
            .decode_sparse_into(sp_valid, &mut ws, &mut list)
            .unwrap_err(),
        Error::ResourceLimit {
            resource: "y_degree",
            required: 1,
            limit: 0
        }
    );
    assert_eq!(list.get(0).unwrap().polynomial(), &saved_cand);

    // Empty matrix passed to decode_matrix_into -> Error::NoInformation, preserving list.
    let zero_offsets = [0usize; 9];
    let zero_mat = MatrixView::<Gf8Small>::new(&zero_offsets, &[]).unwrap();
    assert_eq!(
        dec.decode_matrix_into(zero_mat, valid_ll.as_view(), &mut ws, &mut list)
            .unwrap_err(),
        Error::NoInformation
    );
    assert_eq!(list.get(0).unwrap().polynomial(), &saved_cand);
    assert_eq!(
        dec.decode_sparse_matrix_into(zero_mat, sp_valid, &mut ws, &mut list)
            .unwrap_err(),
        Error::NoInformation
    );
    assert_eq!(list.get(0).unwrap().polynomial(), &saved_cand);

    // Also cover new_binary on Gf8B.
    let bin_dom = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let bin_dec = kv::Decoder::new_binary(
        bin_dom,
        Config::new(4, Budget::Cost(40), Assignment::Greedy),
        limits,
    )
    .unwrap();
    assert_eq!(bin_dec.points().len(), 16);

    for err in [
        Error::DuplicateSymbol { coordinate: 0 },
        Error::InvalidReliability { coordinate: 1 },
        Error::ImpossibleRow { coordinate: 2 },
        Error::UnsatisfiedAssignmentBudget {
            requested: 10,
            assigned: 3,
        },
        Error::NoInformation,
    ] {
        assert!(!err.to_string().is_empty());
    }
}

#[test]
#[should_panic(expected = "offsets length")]
fn sparse_view_panics_on_bad_offsets_len() {
    let _ = SparseView::<Gf8Small>::new(&[0], &[], &[Omitted::Background(0.0)]);
}

#[test]
#[should_panic(expected = "offsets[0] must be 0")]
fn sparse_view_panics_on_nonzero_first_offset() {
    let _ = SparseView::<Gf8Small>::new(&[1, 1], &[], &[Omitted::Background(0.0)]);
}

#[test]
#[should_panic(expected = "monotone")]
fn sparse_view_panics_on_non_monotone_offsets() {
    let s = SparseSymbol {
        symbol: Elem::<Gf8Small>::from_raw(0),
        log_likelihood: 0.0,
    };
    let _ = SparseView::new(&[0, 1, 0], &[s], &[Omitted::Impossible; 2]);
}

#[test]
#[should_panic(expected = "final offset")]
fn sparse_view_panics_on_final_offset_mismatch() {
    let _ = SparseView::<Gf8Small>::new(&[0, 2], &[], &[Omitted::Background(0.0)]);
}

#[test]
#[should_panic(expected = "dimension must be positive")]
fn kv_config_panics_on_zero_dimension() {
    let _ = Config::new(0, Budget::Cost(10), Assignment::Greedy);
}

#[test]
#[should_panic(expected = "exceeds domain length")]
fn kv_decoder_panics_on_dimension_exceeding_domain() {
    let lim = Limits::new(4, 4, 64, 4096, 4096, 100, 8);
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(4).unwrap();
    let _ = kv::Decoder::new_binary(
        dom,
        Config::new(5, Budget::Cost(10), Assignment::Greedy),
        lim,
    );
}
