//! Exact greedy and proportional Kötter–Vardy multiplicity assignment algorithms.

use alloc::vec::Vec;
use core::cmp::Ordering;

use fgf::{Elem, FieldBuffer, FieldElem};
use softmetric::qary::QaryView;

use crate::error::Error;
use crate::geometry::{checked_add, checked_mul, checked_triangular};
use crate::interpolation::{MatrixView, Multiplicity, MultiplicityMatrix};
use crate::kv::sparse::exp_f64;
use crate::kv::{Assignment, AssignmentReport, Budget, Config, SparseView, UniformRowPolicy};
use crate::params::Limits;

#[derive(Clone, Copy, Debug)]
enum CursorSource {
    BgGroup(usize),
    DenseRow(usize),
}

#[derive(Clone, Copy, Debug)]
enum DenseRowStage {
    ReadySecond { sym: usize, prob: f32 },
    NeedSort,
    Sorted { cursor: usize, end: usize },
}

#[derive(Clone, Copy, Debug)]
struct DenseRowState {
    coord: usize,
    first_sym: usize,
    second_sym: usize,
    remaining: usize,
    stage: DenseRowStage,
}

#[derive(Clone, Copy, Debug)]
struct CandidateEntry<F: FieldBuffer> {
    coord: usize,
    sym_idx: u128,
    symbol: Elem<F>,
    prob: f32,
    mult: usize,
    cursor: Option<CursorSource>,
}

#[derive(Clone, Copy, Debug)]
struct BackgroundGroup {
    coord: usize,
    prob: f32,
    total_omitted: u128,
    exp_end: usize,
    next_sym_idx: u128,
    exp_cursor: usize,
    taken: usize,
    init_mult: usize,
}

/// Exact positive rational scale `(num_mant / den_mant) * 2^exp2`.
#[derive(Clone, Copy, Debug)]
struct Scale {
    num_mant: u128,
    den_mant: u128,
    exp2: i32,
}

#[derive(Clone, Copy, Debug)]
struct ProportionalPivot {
    scale: Scale,
    weight: u128,
}

/// Reusable scratch storage for dense and sparse KV multiplicity assignment.
#[derive(Debug)]
pub(crate) struct AssignmentScratch<F: FieldBuffer> {
    probs: Vec<f32>,
    entries: Vec<CandidateEntry<F>>,
    heap: Vec<usize>,
    explicit_indices: Vec<u128>,
    bg_groups: Vec<BackgroundGroup>,
    pivots: Vec<ProportionalPivot>,
    entry_bounds: Vec<(usize, usize)>,
    group_bounds: Vec<(usize, usize)>,
    dense_rows: Vec<DenseRowState>,
    dense_sorted: Vec<(usize, f32)>,
}

impl<F: FieldBuffer> AssignmentScratch<F> {
    /// Construct empty scratch storage (allocates lazily on first assignment).
    #[allow(dead_code)]
    pub(crate) const fn new() -> Self {
        Self {
            probs: Vec::new(),
            entries: Vec::new(),
            heap: Vec::new(),
            explicit_indices: Vec::new(),
            bg_groups: Vec::new(),
            pivots: Vec::new(),
            entry_bounds: Vec::new(),
            group_bounds: Vec::new(),
            dense_rows: Vec::new(),
            dense_sorted: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.entries.clear();
        self.heap.clear();
        self.explicit_indices.clear();
        self.bg_groups.clear();
        self.pivots.clear();
        self.entry_bounds.clear();
        self.group_bounds.clear();
        self.dense_rows.clear();
        self.dense_sorted.clear();
    }
}

/// Assign multiplicities from dense [`QaryView`] into `output`, preserving allocations on warm calls.
#[allow(dead_code)]
pub(crate) fn assign_dense_into<F: FieldBuffer>(
    input: QaryView<'_, F>,
    config: Config,
    limits: Limits,
    scratch: &mut AssignmentScratch<F>,
    output: &mut MultiplicityMatrix<F>,
) -> Result<AssignmentReport, Error> {
    scratch.reset();
    let rows = input.rows();
    if config.assignment() == Assignment::Greedy {
        collect_dense_greedy(input, config, scratch)?;
        finish_assignment(rows, config, limits, Some(input), scratch, output)
    } else {
        collect_dense(input, config, scratch)?;
        finish_assignment(rows, config, limits, None, scratch, output)
    }
}

/// Assign multiplicities from [`SparseView`] into `output`, preserving allocations on warm calls.
#[allow(dead_code)]
pub(crate) fn assign_sparse_into<F: FieldBuffer>(
    input: SparseView<'_, F>,
    config: Config,
    limits: Limits,
    scratch: &mut AssignmentScratch<F>,
    output: &mut MultiplicityMatrix<F>,
) -> Result<AssignmentReport, Error> {
    scratch.reset();
    let rows = input.rows();
    collect_sparse(input, config, scratch)?;
    finish_assignment(rows, config, limits, None, scratch, output)
}

/// Compute summary statistics for an explicit validated [`MatrixView`].
#[allow(dead_code)]
#[must_use]
pub(crate) fn report_for_view<F: FieldBuffer>(view: MatrixView<'_, F>) -> AssignmentReport {
    let mut active_rows = 0usize;
    for coord in 0..view.rows() {
        if let Some(row) = view.row(coord)
            && !row.is_empty()
        {
            active_rows += 1;
        }
    }
    let max_mult = view
        .entries()
        .iter()
        .map(|entry| entry.multiplicity)
        .max()
        .unwrap_or(0);
    AssignmentReport::new(
        view.cost(),
        view.sum(),
        view.entries().len(),
        active_rows,
        max_mult,
    )
}

fn finish_assignment<F: FieldBuffer>(
    rows: usize,
    config: Config,
    limits: Limits,
    dense_input: Option<QaryView<'_, F>>,
    scratch: &mut AssignmentScratch<F>,
    output: &mut MultiplicityMatrix<F>,
) -> Result<AssignmentReport, Error> {
    let budget = config.budget();
    let (total_sum, total_cost) = if matches!(budget, Budget::Sum(0) | Budget::Cost(0)) {
        scratch.entries.clear();
        (0usize, 0usize)
    } else {
        match config.assignment() {
            Assignment::Greedy => run_greedy(budget, limits, dense_input, scratch)?,
            Assignment::Proportional => run_proportional(rows, budget, limits, scratch, false)?,
            Assignment::ProportionalFill => run_proportional(rows, budget, limits, scratch, true)?,
        }
    };

    validate_final_budget_and_limits(budget, limits, total_sum, total_cost)?;
    write_canonical_csr(rows, total_sum, total_cost, scratch, output)
}

fn validate_final_budget_and_limits(
    budget: Budget,
    limits: Limits,
    total_sum: usize,
    total_cost: usize,
) -> Result<(), Error> {
    if total_cost > limits.max_constraints() {
        return Err(Error::ResourceLimit {
            resource: "constraints",
            required: total_cost,
            limit: limits.max_constraints(),
        });
    }
    match budget {
        Budget::Sum(requested) if requested > 0 && total_sum < requested => {
            Err(Error::UnsatisfiedAssignmentBudget {
                requested,
                assigned: total_sum,
            })
        }
        Budget::Cost(requested) if requested > 0 && total_cost == 0 => {
            Err(Error::UnsatisfiedAssignmentBudget {
                requested,
                assigned: 0,
            })
        }
        _ => Ok(()),
    }
}

fn collect_dense_greedy<F: FieldBuffer>(
    input: QaryView<'_, F>,
    config: Config,
    scratch: &mut AssignmentScratch<F>,
) -> Result<(), Error> {
    let rows = input.rows();
    let order = input.order();
    ensure_vec_capacity(&mut scratch.probs, order, "assignment probability row")?;
    scratch.probs.resize(order, 0.0);

    let keep_cap = config.retained_symbols().unwrap_or(order);
    let mut informative_rows = 0usize;
    for coord in 0..rows {
        let msg = input.row(coord).expect("coord < rows");
        #[allow(clippy::float_cmp)]
        let is_uniform = msg.as_slice().iter().all(|&ll| ll == 0.0);
        if is_uniform && config.uniform_rows() == UniformRowPolicy::Erase {
            continue;
        }
        informative_rows += 1;
        msg.probabilities_into(&mut scratch.probs[..order]);

        let mut best_sym = 0usize;
        let mut best_prob = 0.0_f32;
        let mut second_sym = 0usize;
        let mut second_prob = 0.0_f32;
        for (sym_idx, &prob) in scratch.probs[..order].iter().enumerate() {
            if prob > best_prob {
                second_sym = best_sym;
                second_prob = best_prob;
                best_sym = sym_idx;
                best_prob = prob;
            } else if prob > second_prob {
                second_sym = sym_idx;
                second_prob = prob;
            }
        }
        if best_prob <= 0.0 {
            continue;
        }

        let cursor = if second_prob > 0.0 && keep_cap > 1 {
            let row_idx = scratch.dense_rows.len();
            try_push(
                &mut scratch.dense_rows,
                DenseRowState {
                    coord,
                    first_sym: best_sym,
                    second_sym,
                    remaining: keep_cap - 1,
                    stage: DenseRowStage::ReadySecond {
                        sym: second_sym,
                        prob: second_prob,
                    },
                },
                "assignment dense rows",
            )?;
            Some(CursorSource::DenseRow(row_idx))
        } else {
            None
        };

        let sym_u128 = u128::try_from(best_sym).expect("usize fits u128");
        let symbol = Elem::<F>::from_index(sym_u128).expect("index fits field order");
        try_push(
            &mut scratch.entries,
            CandidateEntry {
                coord,
                sym_idx: sym_u128,
                symbol,
                prob: best_prob,
                mult: 0,
                cursor,
            },
            "assignment candidates",
        )?;
    }

    if informative_rows == 0 && config.uniform_rows() == UniformRowPolicy::Erase {
        return Err(Error::NoInformation);
    }
    Ok(())
}

fn collect_dense<F: FieldBuffer>(
    input: QaryView<'_, F>,
    config: Config,
    scratch: &mut AssignmentScratch<F>,
) -> Result<(), Error> {
    let rows = input.rows();
    let order = input.order();
    ensure_vec_capacity(&mut scratch.probs, order, "assignment probability row")?;
    scratch.probs.resize(order, 0.0);

    let mut informative_rows = 0usize;
    for coord in 0..rows {
        let msg = input.row(coord).expect("coord < rows");
        #[allow(clippy::float_cmp)]
        let is_uniform = msg.as_slice().iter().all(|&ll| ll == 0.0);
        if is_uniform && config.uniform_rows() == UniformRowPolicy::Erase {
            continue;
        }
        informative_rows += 1;
        msg.probabilities_into(&mut scratch.probs[..order]);

        let row_start = scratch.entries.len();
        for (sym_idx, &prob) in scratch.probs[..order].iter().enumerate() {
            if prob > 0.0 {
                let sym_u128 = u128::try_from(sym_idx).expect("usize fits u128");
                let symbol = Elem::<F>::from_index(sym_u128).expect("index fits field order");
                try_push(
                    &mut scratch.entries,
                    CandidateEntry {
                        coord,
                        sym_idx: sym_u128,
                        symbol,
                        prob,
                        mult: 0,
                        cursor: None,
                    },
                    "assignment candidates",
                )?;
            }
        }
        apply_retained_cap(&mut scratch.entries, row_start, config.retained_symbols());
    }

    if informative_rows == 0 && config.uniform_rows() == UniformRowPolicy::Erase {
        return Err(Error::NoInformation);
    }
    Ok(())
}

fn collect_sparse<F: FieldBuffer>(
    input: SparseView<'_, F>,
    config: Config,
    scratch: &mut AssignmentScratch<F>,
) -> Result<(), Error> {
    let rows = input.rows();
    let mut informative_rows = 0usize;

    for coord in 0..rows {
        if input.is_row_uniform(coord) && config.uniform_rows() == UniformRowPolicy::Erase {
            continue;
        }
        informative_rows += 1;

        let row = input.row(coord).expect("coord < rows");
        let (mass, bg_exp) = input.row_mass_and_bg_exp(coord);
        let inv_mass = 1.0_f64 / mass;
        let row_start = scratch.entries.len();

        for item in row {
            if item.log_likelihood != f32::NEG_INFINITY {
                #[allow(clippy::cast_possible_truncation)]
                let prob =
                    ((exp_f64(f64::from(item.log_likelihood)) * inv_mass) as f32).clamp(0.0, 1.0);
                if prob > 0.0 {
                    try_push(
                        &mut scratch.entries,
                        CandidateEntry {
                            coord,
                            sym_idx: item.symbol.to_index(),
                            symbol: item.symbol,
                            prob,
                            mult: 0,
                            cursor: None,
                        },
                        "assignment candidates",
                    )?;
                }
            }
        }

        if let Some(keep) = config.retained_symbols() {
            apply_retained_cap(&mut scratch.entries, row_start, Some(keep));
        } else if bg_exp > 0.0 {
            #[allow(clippy::cast_possible_truncation)]
            let bg_prob = ((bg_exp * inv_mass) as f32).clamp(0.0, 1.0);
            if bg_prob > 0.0 {
                let omitted_count = F::ORDER - (row.len() as u128);
                let exp_start = scratch.explicit_indices.len();
                for item in row {
                    try_push(
                        &mut scratch.explicit_indices,
                        item.symbol.to_index(),
                        "sparse explicit symbol indices",
                    )?;
                }
                let exp_end = scratch.explicit_indices.len();
                scratch.explicit_indices[exp_start..exp_end].sort_unstable();

                let mut next_sym_idx = 0_u128;
                let mut exp_cursor = exp_start;
                while exp_cursor < exp_end && scratch.explicit_indices[exp_cursor] == next_sym_idx {
                    next_sym_idx += 1;
                    exp_cursor += 1;
                }

                try_push(
                    &mut scratch.bg_groups,
                    BackgroundGroup {
                        coord,
                        prob: bg_prob,
                        total_omitted: omitted_count,
                        exp_end,
                        next_sym_idx,
                        exp_cursor,
                        taken: 0,
                        init_mult: 0,
                    },
                    "sparse background groups",
                )?;
            }
        }
    }

    if informative_rows == 0 && config.uniform_rows() == UniformRowPolicy::Erase {
        return Err(Error::NoInformation);
    }
    Ok(())
}

fn apply_retained_cap<F: FieldBuffer>(
    entries: &mut Vec<CandidateEntry<F>>,
    row_start: usize,
    retained: Option<usize>,
) {
    let Some(keep) = retained else {
        return;
    };
    let slice = &mut entries[row_start..];
    if slice.len() > keep {
        slice.select_nth_unstable_by(keep - 1, |a, b| {
            b.prob
                .total_cmp(&a.prob)
                .then_with(|| a.sym_idx.cmp(&b.sym_idx))
        });
        entries.truncate(row_start + keep);
    }
}

fn run_greedy<F: FieldBuffer>(
    budget: Budget,
    limits: Limits,
    dense_input: Option<QaryView<'_, F>>,
    scratch: &mut AssignmentScratch<F>,
) -> Result<(usize, usize), Error> {
    if limits.max_multiplicity() == 0 {
        return Ok((0, 0));
    }
    seed_background_cursors(scratch)?;
    let mut total_sum = 0usize;
    let mut total_cost = 0usize;
    run_greedy_loop(
        budget,
        limits,
        dense_input,
        scratch,
        &mut total_sum,
        &mut total_cost,
    )?;
    Ok((total_sum, total_cost))
}

fn seed_background_cursors<F: FieldBuffer>(
    scratch: &mut AssignmentScratch<F>,
) -> Result<(), Error> {
    for g_idx in 0..scratch.bg_groups.len() {
        let coord = scratch.bg_groups[g_idx].coord;
        let prob = scratch.bg_groups[g_idx].prob;
        if let Some((sym_idx, symbol)) =
            next_omitted_symbol::<F>(&mut scratch.bg_groups[g_idx], &scratch.explicit_indices)
        {
            try_push(
                &mut scratch.entries,
                CandidateEntry {
                    coord,
                    sym_idx,
                    symbol,
                    prob,
                    mult: 0,
                    cursor: Some(CursorSource::BgGroup(g_idx)),
                },
                "assignment candidates",
            )?;
        }
    }
    Ok(())
}

fn next_omitted_symbol<F: FieldBuffer>(
    group: &mut BackgroundGroup,
    explicit_indices: &[u128],
) -> Option<(u128, Elem<F>)> {
    if (group.taken as u128) >= group.total_omitted {
        return None;
    }
    let mut idx = group.next_sym_idx;
    let mut cursor = group.exp_cursor;
    while cursor < group.exp_end && explicit_indices[cursor] == idx {
        idx += 1;
        cursor += 1;
    }
    let sym = Elem::<F>::from_index(idx).expect("omitted index fits field order");
    group.taken += 1;
    group.next_sym_idx = idx + 1;
    group.exp_cursor = cursor;
    Some((idx, sym))
}

fn run_greedy_loop<F: FieldBuffer>(
    budget: Budget,
    limits: Limits,
    dense_input: Option<QaryView<'_, F>>,
    scratch: &mut AssignmentScratch<F>,
    total_sum: &mut usize,
    total_cost: &mut usize,
) -> Result<(), Error> {
    let max_mult = limits.max_multiplicity();
    if max_mult == 0 {
        return Ok(());
    }
    scratch.heap.clear();
    for (idx, entry) in scratch.entries.iter().enumerate() {
        if entry.mult < max_mult {
            try_push(&mut scratch.heap, idx, "assignment heap")?;
        }
    }
    heap_build(&scratch.entries, &mut scratch.heap);

    match budget {
        Budget::Sum(target_sum) => {
            while *total_sum < target_sum {
                let Some(&top_idx) = scratch.heap.first() else {
                    break;
                };
                let entry = scratch.entries[top_idx];
                if entry.mult >= max_mult {
                    heap_pop(&scratch.entries, &mut scratch.heap);
                    continue;
                }
                let delta_cost = entry.mult + 1;
                let next_sum = checked_add(*total_sum, 1, "multiplicity sum")?;
                let next_cost = checked_add(*total_cost, delta_cost, "assignment cost")?;
                if next_cost > limits.max_constraints() {
                    return Err(Error::ResourceLimit {
                        resource: "constraints",
                        required: next_cost,
                        limit: limits.max_constraints(),
                    });
                }
                scratch.entries[top_idx].mult += 1;
                *total_sum = next_sum;
                *total_cost = next_cost;
                heap_sift_down(&scratch.entries, &mut scratch.heap, 0);

                if *total_sum < target_sum {
                    maybe_spawn_cursor(top_idx, dense_input, scratch)?;
                }
            }
        }
        Budget::Cost(target_cost) => {
            while *total_cost < target_cost {
                let Some(&top_idx) = scratch.heap.first() else {
                    break;
                };
                let entry = scratch.entries[top_idx];
                if entry.mult >= max_mult {
                    heap_pop(&scratch.entries, &mut scratch.heap);
                    continue;
                }
                let delta_cost = entry.mult + 1;
                let Some(next_cost) = total_cost.checked_add(delta_cost) else {
                    heap_pop(&scratch.entries, &mut scratch.heap);
                    continue;
                };
                if next_cost > target_cost {
                    heap_pop(&scratch.entries, &mut scratch.heap);
                    continue;
                }
                if next_cost > limits.max_constraints() {
                    return Err(Error::ResourceLimit {
                        resource: "constraints",
                        required: next_cost,
                        limit: limits.max_constraints(),
                    });
                }
                let next_sum = checked_add(*total_sum, 1, "multiplicity sum")?;
                scratch.entries[top_idx].mult += 1;
                *total_sum = next_sum;
                *total_cost = next_cost;
                heap_sift_down(&scratch.entries, &mut scratch.heap, 0);

                if *total_cost < target_cost {
                    maybe_spawn_cursor(top_idx, dense_input, scratch)?;
                }
            }
        }
    }

    Ok(())
}

fn maybe_spawn_cursor<F: FieldBuffer>(
    entry_idx: usize,
    dense_input: Option<QaryView<'_, F>>,
    scratch: &mut AssignmentScratch<F>,
) -> Result<(), Error> {
    let Some(source) = scratch.entries[entry_idx].cursor.take() else {
        return Ok(());
    };
    match source {
        CursorSource::BgGroup(g_idx) => {
            let coord = scratch.bg_groups[g_idx].coord;
            let prob = scratch.bg_groups[g_idx].prob;
            if let Some((sym_idx, symbol)) =
                next_omitted_symbol::<F>(&mut scratch.bg_groups[g_idx], &scratch.explicit_indices)
            {
                push_heap_entry(
                    coord,
                    sym_idx,
                    symbol,
                    prob,
                    Some(CursorSource::BgGroup(g_idx)),
                    scratch,
                )?;
            }
        }
        CursorSource::DenseRow(r_idx) => {
            let coord = scratch.dense_rows[r_idx].coord;
            let emitted = match scratch.dense_rows[r_idx].stage {
                DenseRowStage::ReadySecond { sym, prob } => {
                    scratch.dense_rows[r_idx].remaining -= 1;
                    scratch.dense_rows[r_idx].stage = DenseRowStage::NeedSort;
                    let keep = scratch.dense_rows[r_idx].remaining > 0;
                    Some((sym, prob, keep))
                }
                DenseRowStage::NeedSort => {
                    let input = dense_input.expect("dense row cursor requires dense input");
                    let order = input.order();
                    let first_sym = scratch.dense_rows[r_idx].first_sym;
                    let second_sym = scratch.dense_rows[r_idx].second_sym;
                    let remaining = scratch.dense_rows[r_idx].remaining;
                    input
                        .row(coord)
                        .expect("coord < rows")
                        .probabilities_into(&mut scratch.probs[..order]);
                    let start = scratch.dense_sorted.len();
                    for (sym_idx, &prob) in scratch.probs[..order].iter().enumerate() {
                        if prob > 0.0 && sym_idx != first_sym && sym_idx != second_sym {
                            try_push(
                                &mut scratch.dense_sorted,
                                (sym_idx, prob),
                                "assignment dense sorted row",
                            )?;
                        }
                    }
                    scratch.dense_sorted[start..]
                        .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    if scratch.dense_sorted.len() - start > remaining {
                        scratch.dense_sorted.truncate(start + remaining);
                    }
                    let end = scratch.dense_sorted.len();
                    if start == end {
                        scratch.dense_rows[r_idx].remaining = 0;
                        scratch.dense_rows[r_idx].stage =
                            DenseRowStage::Sorted { cursor: end, end };
                        None
                    } else {
                        let (sym, prob) = scratch.dense_sorted[start];
                        let next_cursor = start + 1;
                        scratch.dense_rows[r_idx].remaining -= 1;
                        scratch.dense_rows[r_idx].stage = DenseRowStage::Sorted {
                            cursor: next_cursor,
                            end,
                        };
                        let keep = next_cursor < end && scratch.dense_rows[r_idx].remaining > 0;
                        Some((sym, prob, keep))
                    }
                }
                DenseRowStage::Sorted { cursor, end } => {
                    let (sym, prob) = scratch.dense_sorted[cursor];
                    let next_cursor = cursor + 1;
                    scratch.dense_rows[r_idx].remaining -= 1;
                    scratch.dense_rows[r_idx].stage = DenseRowStage::Sorted {
                        cursor: next_cursor,
                        end,
                    };
                    let keep = next_cursor < end && scratch.dense_rows[r_idx].remaining > 0;
                    Some((sym, prob, keep))
                }
            };
            if let Some((sym_idx, prob, keep)) = emitted {
                let sym_u128 = u128::try_from(sym_idx).expect("usize fits u128");
                let symbol = Elem::<F>::from_index(sym_u128).expect("index fits field order");
                let next_source = keep.then_some(CursorSource::DenseRow(r_idx));
                push_heap_entry(coord, sym_u128, symbol, prob, next_source, scratch)?;
            }
        }
    }
    Ok(())
}

fn push_heap_entry<F: FieldBuffer>(
    coord: usize,
    sym_idx: u128,
    symbol: Elem<F>,
    prob: f32,
    cursor: Option<CursorSource>,
    scratch: &mut AssignmentScratch<F>,
) -> Result<(), Error> {
    let new_idx = scratch.entries.len();
    try_push(
        &mut scratch.entries,
        CandidateEntry {
            coord,
            sym_idx,
            symbol,
            prob,
            mult: 0,
            cursor,
        },
        "assignment candidates",
    )?;
    try_push(&mut scratch.heap, new_idx, "assignment heap")?;
    let last = scratch.heap.len() - 1;
    heap_sift_up(&scratch.entries, &mut scratch.heap, last);
    Ok(())
}

fn run_proportional<F: FieldBuffer>(
    rows: usize,
    budget: Budget,
    limits: Limits,
    scratch: &mut AssignmentScratch<F>,
    fill_residual: bool,
) -> Result<(usize, usize), Error> {
    let max_mult = limits.max_multiplicity();
    if max_mult == 0 || (scratch.entries.is_empty() && scratch.bg_groups.is_empty()) {
        return Ok((0, 0));
    }

    let budget_val = match budget {
        Budget::Sum(s) => s,
        Budget::Cost(c) => c,
    };
    let budget_u128 = budget_val as u128;

    // Saturate all eligible symbols at `max_mult` directly if that already fits `budget`.
    if eval_max_metric(budget, max_mult, scratch) <= budget_u128 {
        for entry in &mut scratch.entries {
            entry.mult = max_mult;
        }
        materialize_all_background_groups(max_mult, scratch)?;
        return sum_and_cost_entries(&scratch.entries);
    }

    let (lo_scale, mut hi_bp) = bisect_f64_scale(budget, budget_u128, max_mult, scratch);
    hi_bp = resolve_exact_breakpoints(lo_scale, hi_bp, budget, budget_u128, max_mult, scratch)?;

    for (idx, entry) in scratch.entries.iter_mut().enumerate() {
        entry.mult = scratch.entry_bounds[idx].0;
    }
    for g_idx in 0..scratch.bg_groups.len() {
        let init_mult = scratch.group_bounds[g_idx].0;
        scratch.bg_groups[g_idx].init_mult = init_mult;
        if init_mult > 0 {
            materialize_background_group(g_idx, init_mult, scratch)?;
        }
    }

    let (mut total_sum, mut total_cost) = sum_and_cost_entries(&scratch.entries)?;
    if total_cost > limits.max_constraints() {
        return Err(Error::ResourceLimit {
            resource: "constraints",
            required: total_cost,
            limit: limits.max_constraints(),
        });
    }

    if budget_has_headroom(budget, total_sum, total_cost) {
        apply_hi_breakpoint_ties(
            rows,
            budget,
            limits,
            hi_bp,
            max_mult,
            scratch,
            &mut total_sum,
            &mut total_cost,
        )?;
    }

    if fill_residual && budget_has_headroom(budget, total_sum, total_cost) {
        seed_background_cursors(scratch)?;
        run_greedy_loop(
            budget,
            limits,
            None,
            scratch,
            &mut total_sum,
            &mut total_cost,
        )?;
    }

    Ok((total_sum, total_cost))
}

#[inline]
const fn budget_has_headroom(budget: Budget, total_sum: usize, total_cost: usize) -> bool {
    match budget {
        Budget::Sum(target_sum) => total_sum < target_sum,
        Budget::Cost(target_cost) => total_cost < target_cost,
    }
}

/// Exact IEEE-754 bit-space bisection narrowing `lambda` to 1 ULP in <= 63 steps.
fn bisect_f64_scale<F: FieldBuffer>(
    budget: Budget,
    budget_u128: u128,
    max_mult: usize,
    scratch: &AssignmentScratch<F>,
) -> (Option<Scale>, Scale) {
    let mut p_min = f32::MAX;
    for entry in &scratch.entries {
        if entry.prob < p_min {
            p_min = entry.prob;
        }
    }
    for group in &scratch.bg_groups {
        if group.prob < p_min {
            p_min = group.prob;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let hi_f64 = ((max_mult as f64) / f64::from(p_min)) * 2.0;
    let mut lo_bits = 0_u64;
    let mut hi_bits = hi_f64.to_bits();

    while hi_bits - lo_bits > 1 {
        let mid_bits = lo_bits + ((hi_bits - lo_bits) >> 1);
        let mid_scale = Scale::from_f64(f64::from_bits(mid_bits));
        if eval_scale_metric(mid_scale, budget, max_mult, scratch) <= budget_u128 {
            lo_bits = mid_bits;
        } else {
            hi_bits = mid_bits;
        }
    }

    let lo_scale = (lo_bits != 0).then(|| Scale::from_f64(f64::from_bits(lo_bits)));
    let hi_bp = Scale::from_f64(f64::from_bits(hi_bits));
    (lo_scale, hi_bp)
}

/// Exact rational breakpoint search inside `(lo_scale, hi_bp)`.
fn resolve_exact_breakpoints<F: FieldBuffer>(
    lo_scale: Option<Scale>,
    mut hi_bp: Scale,
    budget: Budget,
    budget_u128: u128,
    max_mult: usize,
    scratch: &mut AssignmentScratch<F>,
) -> Result<Scale, Error> {
    init_bounds(lo_scale, hi_bp, max_mult, scratch)?;
    while has_open_bounds(scratch) {
        let mid_bp = select_weighted_median_breakpoint(scratch)?;
        if eval_scale_metric(mid_bp, budget, max_mult, scratch) <= budget_u128 {
            for (idx, bound) in scratch.entry_bounds.iter_mut().enumerate() {
                if bound.0 < bound.1 {
                    bound.0 = eval_mult_and_exact(mid_bp, scratch.entries[idx].prob, max_mult).0;
                }
            }
            for (idx, bound) in scratch.group_bounds.iter_mut().enumerate() {
                if bound.0 < bound.1 {
                    bound.0 = eval_mult_and_exact(mid_bp, scratch.bg_groups[idx].prob, max_mult).0;
                }
            }
        } else {
            hi_bp = mid_bp;
            shrink_upper_bounds(
                &mut scratch.entry_bounds,
                &scratch.entries,
                mid_bp,
                max_mult,
                |e| e.prob,
            );
            shrink_upper_bounds(
                &mut scratch.group_bounds,
                &scratch.bg_groups,
                mid_bp,
                max_mult,
                |g| g.prob,
            );
        }
    }
    Ok(hi_bp)
}

fn shrink_upper_bounds<T>(
    bounds: &mut [(usize, usize)],
    items: &[T],
    mid_bp: Scale,
    max_mult: usize,
    prob_fn: fn(&T) -> f32,
) {
    for (idx, bound) in bounds.iter_mut().enumerate() {
        if bound.0 < bound.1 {
            let (q, exact) = eval_mult_and_exact(mid_bp, prob_fn(&items[idx]), max_mult);
            let upper = q - usize::from(exact);
            if upper < bound.1 {
                bound.1 = upper;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_hi_breakpoint_ties<F: FieldBuffer>(
    rows: usize,
    budget: Budget,
    limits: Limits,
    hi_bp: Scale,
    max_mult: usize,
    scratch: &mut AssignmentScratch<F>,
    total_sum: &mut usize,
    total_cost: &mut usize,
) -> Result<(), Error> {
    scratch.entries.sort_unstable_by(|a, b| {
        a.coord
            .cmp(&b.coord)
            .then_with(|| a.sym_idx.cmp(&b.sym_idx))
    });
    let orig_entries_len = scratch.entries.len();
    let mut e_cursor = 0usize;
    let mut g_cursor = 0usize;

    for coord in 0..rows {
        while e_cursor < orig_entries_len && scratch.entries[e_cursor].coord < coord {
            e_cursor += 1;
        }
        let e_start = e_cursor;
        while e_cursor < orig_entries_len && scratch.entries[e_cursor].coord == coord {
            e_cursor += 1;
        }
        let e_end = e_cursor;

        while g_cursor < scratch.bg_groups.len() && scratch.bg_groups[g_cursor].coord < coord {
            g_cursor += 1;
        }
        let active_group = find_jumping_group(&scratch.bg_groups, g_cursor, coord, hi_bp, max_mult);

        let keep_going = apply_row_ties(
            coord,
            e_start,
            e_end,
            active_group,
            budget,
            limits,
            hi_bp,
            max_mult,
            scratch,
            total_sum,
            total_cost,
        )?;
        if !keep_going {
            break;
        }
    }

    Ok(())
}

fn find_jumping_group(
    groups: &[BackgroundGroup],
    g_cursor: usize,
    coord: usize,
    hi_bp: Scale,
    max_mult: usize,
) -> Option<usize> {
    let g = groups.get(g_cursor)?;
    if g.coord != coord || (g.taken as u128) >= g.total_omitted || g.init_mult >= max_mult {
        return None;
    }
    let (q, exact) = eval_mult_and_exact(hi_bp, g.prob, max_mult);
    (exact && q == g.init_mult + 1).then_some(g_cursor)
}

#[allow(clippy::too_many_arguments)]
fn apply_row_ties<F: FieldBuffer>(
    coord: usize,
    e_start: usize,
    e_end: usize,
    active_group: Option<usize>,
    budget: Budget,
    limits: Limits,
    hi_bp: Scale,
    max_mult: usize,
    scratch: &mut AssignmentScratch<F>,
    total_sum: &mut usize,
    total_cost: &mut usize,
) -> Result<bool, Error> {
    let mut e_idx = e_start;
    loop {
        let next_explicit_sym = (e_idx < e_end).then(|| scratch.entries[e_idx].sym_idx);
        let next_omitted_sym = active_group.and_then(|g_idx| {
            peek_omitted_sym_idx(&mut scratch.bg_groups[g_idx], &scratch.explicit_indices)
        });

        let take_omitted = match (next_explicit_sym, next_omitted_sym) {
            (None, None) => return Ok(true),
            (Some(_), None) => false,
            (None, Some(_)) => true,
            (Some(exp_sym), Some(om_sym)) => om_sym < exp_sym,
        };

        if take_omitted {
            let g_idx = active_group.expect("omitted symbol exists");
            if !can_admit_tie(budget, *total_sum, *total_cost, 1) {
                return Ok(false);
            }
            let (next_sum, next_cost) = checked_step_limits(*total_sum, *total_cost, 1, limits)?;
            let prob = scratch.bg_groups[g_idx].prob;
            let (sym_idx, symbol) =
                next_omitted_symbol::<F>(&mut scratch.bg_groups[g_idx], &scratch.explicit_indices)
                    .expect("peeked omitted symbol exists");
            try_push(
                &mut scratch.entries,
                CandidateEntry {
                    coord,
                    sym_idx,
                    symbol,
                    prob,
                    mult: 1,
                    cursor: None,
                },
                "assignment candidates",
            )?;
            *total_sum = next_sum;
            *total_cost = next_cost;
        } else {
            let entry = scratch.entries[e_idx];
            e_idx += 1;
            if entry.mult >= max_mult {
                continue;
            }
            let (q, exact) = eval_mult_and_exact(hi_bp, entry.prob, max_mult);
            if !(exact && q == entry.mult + 1) {
                continue;
            }
            let delta_cost = entry.mult + 1;
            if !can_admit_tie(budget, *total_sum, *total_cost, delta_cost) {
                return Ok(false);
            }
            let (next_sum, next_cost) =
                checked_step_limits(*total_sum, *total_cost, delta_cost, limits)?;
            scratch.entries[e_idx - 1].mult += 1;
            *total_sum = next_sum;
            *total_cost = next_cost;
        }
    }
}

fn checked_step_limits(
    total_sum: usize,
    total_cost: usize,
    delta_cost: usize,
    limits: Limits,
) -> Result<(usize, usize), Error> {
    let next_sum = checked_add(total_sum, 1, "multiplicity sum")?;
    let next_cost = checked_add(total_cost, delta_cost, "assignment cost")?;
    if next_cost > limits.max_constraints() {
        return Err(Error::ResourceLimit {
            resource: "constraints",
            required: next_cost,
            limit: limits.max_constraints(),
        });
    }
    Ok((next_sum, next_cost))
}

fn can_admit_tie(budget: Budget, total_sum: usize, total_cost: usize, delta_cost: usize) -> bool {
    match budget {
        Budget::Sum(target_sum) => total_sum < target_sum,
        Budget::Cost(target_cost) => total_cost
            .checked_add(delta_cost)
            .is_some_and(|next| next <= target_cost),
    }
}

fn peek_omitted_sym_idx(group: &mut BackgroundGroup, explicit_indices: &[u128]) -> Option<u128> {
    if (group.taken as u128) >= group.total_omitted {
        return None;
    }
    let mut idx = group.next_sym_idx;
    let mut cursor = group.exp_cursor;
    while cursor < group.exp_end && explicit_indices[cursor] == idx {
        idx += 1;
        cursor += 1;
    }
    group.next_sym_idx = idx;
    group.exp_cursor = cursor;
    Some(idx)
}

fn materialize_all_background_groups<F: FieldBuffer>(
    mult: usize,
    scratch: &mut AssignmentScratch<F>,
) -> Result<(), Error> {
    for g_idx in 0..scratch.bg_groups.len() {
        materialize_background_group(g_idx, mult, scratch)?;
    }
    Ok(())
}

fn materialize_background_group<F: FieldBuffer>(
    g_idx: usize,
    mult: usize,
    scratch: &mut AssignmentScratch<F>,
) -> Result<(), Error> {
    let coord = scratch.bg_groups[g_idx].coord;
    let prob = scratch.bg_groups[g_idx].prob;
    while let Some((sym_idx, symbol)) =
        next_omitted_symbol::<F>(&mut scratch.bg_groups[g_idx], &scratch.explicit_indices)
    {
        try_push(
            &mut scratch.entries,
            CandidateEntry {
                coord,
                sym_idx,
                symbol,
                prob,
                mult,
                cursor: None,
            },
            "assignment candidates",
        )?;
    }
    Ok(())
}

fn sum_and_cost_entries<F: FieldBuffer>(
    entries: &[CandidateEntry<F>],
) -> Result<(usize, usize), Error> {
    let mut total_sum = 0usize;
    let mut total_cost = 0usize;
    for entry in entries {
        if entry.mult > 0 {
            total_sum = checked_add(total_sum, entry.mult, "multiplicity sum")?;
            let term = checked_triangular(entry.mult, "assignment cost")?;
            total_cost = checked_add(total_cost, term, "assignment cost")?;
        }
    }
    Ok((total_sum, total_cost))
}

fn eval_max_metric<F: FieldBuffer>(
    budget: Budget,
    max_mult: usize,
    scratch: &AssignmentScratch<F>,
) -> u128 {
    let m = max_mult as u128;
    let unit = match budget {
        Budget::Sum(_) => m,
        Budget::Cost(_) => m.saturating_mul(m.saturating_add(1)) / 2,
    };
    let explicit_total = (scratch.entries.len() as u128).saturating_mul(unit);
    let mut acc = explicit_total;
    for group in &scratch.bg_groups {
        acc = acc.saturating_add(group.total_omitted.saturating_mul(unit));
    }
    acc
}

fn eval_scale_metric<F: FieldBuffer>(
    scale: Scale,
    budget: Budget,
    max_mult: usize,
    scratch: &AssignmentScratch<F>,
) -> u128 {
    let mut acc = 0_u128;
    match budget {
        Budget::Sum(_) => {
            for entry in &scratch.entries {
                let m = eval_mult_and_exact(scale, entry.prob, max_mult).0 as u128;
                acc = acc.saturating_add(m);
            }
            for group in &scratch.bg_groups {
                let m = eval_mult_and_exact(scale, group.prob, max_mult).0 as u128;
                acc = acc.saturating_add(group.total_omitted.saturating_mul(m));
            }
        }
        Budget::Cost(_) => {
            for entry in &scratch.entries {
                let m = eval_mult_and_exact(scale, entry.prob, max_mult).0 as u128;
                acc = acc.saturating_add(m.saturating_mul(m.saturating_add(1)) / 2);
            }
            for group in &scratch.bg_groups {
                let m = eval_mult_and_exact(scale, group.prob, max_mult).0 as u128;
                let term = m.saturating_mul(m.saturating_add(1)) / 2;
                acc = acc.saturating_add(group.total_omitted.saturating_mul(term));
            }
        }
    }
    acc
}

fn init_bounds<F: FieldBuffer>(
    lo_scale: Option<Scale>,
    hi_bp: Scale,
    max_mult: usize,
    scratch: &mut AssignmentScratch<F>,
) -> Result<(), Error> {
    scratch.entry_bounds.clear();
    scratch.group_bounds.clear();
    for entry in &scratch.entries {
        let lower = lo_scale.map_or(0, |s| eval_mult_and_exact(s, entry.prob, max_mult).0);
        let (q, exact) = eval_mult_and_exact(hi_bp, entry.prob, max_mult);
        let upper = q - usize::from(exact);
        try_push(
            &mut scratch.entry_bounds,
            (lower, upper.max(lower)),
            "proportional entry bounds",
        )?;
    }
    for group in &scratch.bg_groups {
        let lower = lo_scale.map_or(0, |s| eval_mult_and_exact(s, group.prob, max_mult).0);
        let (q, exact) = eval_mult_and_exact(hi_bp, group.prob, max_mult);
        let upper = q - usize::from(exact);
        try_push(
            &mut scratch.group_bounds,
            (lower, upper.max(lower)),
            "proportional group bounds",
        )?;
    }
    Ok(())
}

fn has_open_bounds<F: FieldBuffer>(scratch: &AssignmentScratch<F>) -> bool {
    scratch.entry_bounds.iter().any(|&(l, r)| l < r)
        || scratch.group_bounds.iter().any(|&(l, r)| l < r)
}

fn select_weighted_median_breakpoint<F: FieldBuffer>(
    scratch: &mut AssignmentScratch<F>,
) -> Result<Scale, Error> {
    scratch.pivots.clear();
    let mut total_weight = 0_u128;

    for (idx, &(l, r)) in scratch.entry_bounds.iter().enumerate() {
        if l < r {
            let mid_k = l + (r - l).div_ceil(2);
            let weight = (r - l) as u128;
            total_weight = total_weight.saturating_add(weight);
            try_push(
                &mut scratch.pivots,
                ProportionalPivot {
                    scale: Scale::from_breakpoint(mid_k, scratch.entries[idx].prob),
                    weight,
                },
                "proportional pivots",
            )?;
        }
    }
    for (idx, &(l, r)) in scratch.group_bounds.iter().enumerate() {
        if l < r {
            let mid_k = l + (r - l).div_ceil(2);
            let weight = (r - l) as u128;
            total_weight = total_weight.saturating_add(weight);
            try_push(
                &mut scratch.pivots,
                ProportionalPivot {
                    scale: Scale::from_breakpoint(mid_k, scratch.bg_groups[idx].prob),
                    weight,
                },
                "proportional pivots",
            )?;
        }
    }

    if scratch.pivots.len() == 1 {
        return Ok(scratch.pivots[0].scale);
    }

    scratch
        .pivots
        .sort_unstable_by(|a, b| compare_scales(a.scale, b.scale));
    let mut acc = 0_u128;
    for pivot in &scratch.pivots {
        acc = acc.saturating_add(pivot.weight);
        if acc >= total_weight.div_ceil(2) {
            return Ok(pivot.scale);
        }
    }
    Ok(scratch.pivots[scratch.pivots.len() - 1].scale)
}

impl Scale {
    #[inline]
    fn from_f64(value: f64) -> Self {
        debug_assert!(value.is_finite() && value > 0.0);
        let bits = value.to_bits();
        let e = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & 0x000f_ffff_ffff_ffff;
        if e == 0 {
            Self {
                num_mant: u128::from(frac),
                den_mant: 1,
                exp2: -1074,
            }
        } else {
            Self {
                num_mant: u128::from((1_u64 << 52) | frac),
                den_mant: 1,
                exp2: e - 1075,
            }
        }
    }

    #[inline]
    fn from_breakpoint(k: usize, prob: f32) -> Self {
        debug_assert!(k >= 1);
        let (p_mant, p_exp) = decompose_positive_f32(prob);
        Self {
            num_mant: k as u128,
            den_mant: p_mant,
            exp2: -p_exp,
        }
    }
}

/// Compare `lhs * 2^exp_a` against `rhs * 2^exp_b` without overflow or division.
#[inline]
fn compare_shifted_u128(lhs: u128, exp_a: i32, rhs: u128, exp_b: i32) -> Ordering {
    let shift = exp_a - exp_b;
    match shift.cmp(&0) {
        Ordering::Greater => {
            let s = shift.unsigned_abs();
            if s > lhs.leading_zeros() {
                Ordering::Greater
            } else {
                (lhs << s).cmp(&rhs)
            }
        }
        Ordering::Less => {
            let s = shift.unsigned_abs();
            if s > rhs.leading_zeros() {
                Ordering::Less
            } else {
                lhs.cmp(&(rhs << s))
            }
        }
        Ordering::Equal => lhs.cmp(&rhs),
    }
}

/// Exact comparison of two positive rational scales `a` and `b`.
#[inline]
fn compare_scales(a: Scale, b: Scale) -> Ordering {
    let lhs = a.num_mant * b.den_mant;
    let rhs = b.num_mant * a.den_mant;
    compare_shifted_u128(lhs, a.exp2, rhs, b.exp2)
}

/// Exact computation of `(min(max_mult, floor(scale * prob)), is_exact_integer_not_above_cap)`.
#[inline]
fn eval_mult_and_exact(scale: Scale, prob: f32, max_mult: usize) -> (usize, bool) {
    let (p_mant, p_exp) = decompose_positive_f32(prob);
    let numerator = scale.num_mant * p_mant;
    let exp = scale.exp2 + p_exp;
    let max_u128 = max_mult as u128;

    if exp >= 0 {
        let shift = exp.unsigned_abs();
        let cap_rhs = max_u128 * scale.den_mant;
        if shift > numerator.leading_zeros() {
            return (max_mult, false);
        }
        let scaled = numerator << shift;
        if scaled > cap_rhs {
            return (max_mult, false);
        }
        if scaled == cap_rhs {
            return (max_mult, true);
        }
        let q = usize::try_from(scaled / scale.den_mant).expect("q < max_mult fits usize");
        let rem = scaled % scale.den_mant;
        (q, rem == 0)
    } else {
        let ashift = exp.unsigned_abs();
        if ashift > scale.den_mant.leading_zeros() {
            return (0, false);
        }
        let scaled_den = scale.den_mant << ashift;
        let q_u128 = numerator / scaled_den;
        let rem = numerator % scaled_den;
        if q_u128 > max_u128 {
            return (max_mult, false);
        }
        if q_u128 == max_u128 {
            return (max_mult, rem == 0);
        }
        let q = usize::try_from(q_u128).expect("q_u128 < max_mult fits usize");
        (q, rem == 0)
    }
}

#[inline]
fn decompose_positive_f32(p: f32) -> (u128, i32) {
    debug_assert!(p.is_finite() && p > 0.0);
    let bits = p.to_bits();
    let e = ((bits >> 23) & 0xff).cast_signed();
    let frac = bits & 0x7f_ffff;
    if e == 0 {
        (u128::from(frac), -149)
    } else {
        (u128::from((1_u32 << 23) | frac), e - 150)
    }
}

/// Exact comparison of `prob_a / (mult_a + 1)` vs `prob_b / (mult_b + 1)` without float division.
#[inline]
fn compare_marginal(prob_a: f32, mult_a: usize, prob_b: f32, mult_b: usize) -> Ordering {
    let (mant_a, exp_a) = decompose_positive_f32(prob_a);
    let (mant_b, exp_b) = decompose_positive_f32(prob_b);
    let lhs = mant_a * ((mult_b as u128) + 1);
    let rhs = mant_b * ((mult_a as u128) + 1);
    compare_shifted_u128(lhs, exp_a, rhs, exp_b)
}

#[inline]
fn greedy_entry_cmp<F: FieldBuffer>(a: &CandidateEntry<F>, b: &CandidateEntry<F>) -> Ordering {
    compare_marginal(a.prob, a.mult, b.prob, b.mult)
        .then_with(|| b.coord.cmp(&a.coord))
        .then_with(|| b.sym_idx.cmp(&a.sym_idx))
}

fn heap_build<F: FieldBuffer>(entries: &[CandidateEntry<F>], heap: &mut [usize]) {
    if heap.len() <= 1 {
        return;
    }
    let mut start = (heap.len() / 2).saturating_sub(1);
    loop {
        heap_sift_down(entries, heap, start);
        if start == 0 {
            break;
        }
        start -= 1;
    }
}

fn heap_sift_up<F: FieldBuffer>(entries: &[CandidateEntry<F>], heap: &mut [usize], mut idx: usize) {
    let item = heap[idx];
    while idx > 0 {
        let parent = (idx - 1) / 2;
        let parent_item = heap[parent];
        if greedy_entry_cmp(&entries[item], &entries[parent_item]) == Ordering::Greater {
            heap[idx] = parent_item;
            idx = parent;
        } else {
            break;
        }
    }
    heap[idx] = item;
}

fn heap_sift_down<F: FieldBuffer>(
    entries: &[CandidateEntry<F>],
    heap: &mut [usize],
    mut idx: usize,
) {
    let len = heap.len();
    if idx >= len {
        return;
    }
    let item = heap[idx];
    loop {
        let left = idx * 2 + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let best_child = if right < len
            && greedy_entry_cmp(&entries[heap[right]], &entries[heap[left]]) == Ordering::Greater
        {
            right
        } else {
            left
        };
        if greedy_entry_cmp(&entries[heap[best_child]], &entries[item]) == Ordering::Greater {
            heap[idx] = heap[best_child];
            idx = best_child;
        } else {
            break;
        }
    }
    heap[idx] = item;
}

fn heap_pop<F: FieldBuffer>(entries: &[CandidateEntry<F>], heap: &mut Vec<usize>) {
    let Some(last) = heap.pop() else {
        return;
    };
    if !heap.is_empty() {
        heap[0] = last;
        heap_sift_down(entries, heap, 0);
    }
}

fn write_canonical_csr<F: FieldBuffer>(
    rows: usize,
    total_sum: usize,
    total_cost: usize,
    scratch: &mut AssignmentScratch<F>,
    output: &mut MultiplicityMatrix<F>,
) -> Result<AssignmentReport, Error> {
    let mut nonzero_count = 0usize;
    let mut max_mult = 0usize;
    for read_idx in 0..scratch.entries.len() {
        let entry = scratch.entries[read_idx];
        if entry.mult > 0 {
            if entry.mult > max_mult {
                max_mult = entry.mult;
            }
            scratch.entries[nonzero_count] = entry;
            nonzero_count += 1;
        }
    }
    scratch.entries[..nonzero_count].sort_unstable_by(|a, b| {
        a.coord
            .cmp(&b.coord)
            .then_with(|| a.sym_idx.cmp(&b.sym_idx))
    });

    let (offsets, entries, out_cost, out_sum) = output.raw_buffers_mut(rows);
    offsets.fill(0);
    if entries.capacity() < nonzero_count {
        let extra = nonzero_count - entries.capacity();
        let bytes = checked_mul(
            nonzero_count,
            core::mem::size_of::<Multiplicity<F>>(),
            "multiplicity matrix entries",
        )?;
        entries
            .try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }

    let mut prev_coord = 0usize;
    let mut active_rows = 0usize;
    let mut row_has_entry = false;

    for entry in &scratch.entries[..nonzero_count] {
        while prev_coord < entry.coord {
            prev_coord += 1;
            offsets[prev_coord] = entries.len();
            row_has_entry = false;
        }
        if !row_has_entry {
            active_rows += 1;
            row_has_entry = true;
        }
        entries.push(Multiplicity {
            symbol: entry.symbol,
            multiplicity: entry.mult,
        });
    }
    while prev_coord < rows {
        prev_coord += 1;
        offsets[prev_coord] = entries.len();
    }
    *out_cost = total_cost;
    *out_sum = total_sum;

    Ok(AssignmentReport::new(
        total_cost,
        total_sum,
        nonzero_count,
        active_rows,
        max_mult,
    ))
}

fn ensure_vec_capacity<T>(
    vec: &mut Vec<T>,
    needed: usize,
    resource: &'static str,
) -> Result<(), Error> {
    if vec.capacity() < needed {
        let extra = needed - vec.capacity();
        let bytes = checked_mul(needed, core::mem::size_of::<T>(), resource)?;
        vec.try_reserve_exact(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    Ok(())
}

fn try_push<T>(vec: &mut Vec<T>, value: T, resource: &'static str) -> Result<(), Error> {
    if vec.len() == vec.capacity() {
        let next = vec.len().saturating_mul(2).max(16);
        let next = if next == vec.len() {
            checked_add(vec.len(), 1, resource)?
        } else {
            next
        };
        let extra = next - vec.len();
        let bytes = checked_mul(next, core::mem::size_of::<T>(), resource)?;
        vec.try_reserve(extra)
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    vec.push(value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use fgf::binary::{Normal, Polynomial, Rijndael64};
    use fgf::extension::Extension;
    use fgf::{Elem, Field, FieldElem, FiniteField};
    use softmetric::qary::QarySlab;

    use super::*;
    use crate::kv::Omitted;
    use crate::kv::SparseSymbol;

    type Gf4 = FiniteField<2, 2, Polynomial<0x7>>;
    type Gf4Normal = FiniteField<2, 2, Normal<0x7, 2>>;
    type F5 = FiniteField<5, 1>;
    type Gf64Tower = FiniteField<2, 64, Extension<Rijndael64, 2>>;

    fn elem<F: Field>(idx: u128) -> Elem<F> {
        Elem::<F>::from_index(idx).expect("valid index")
    }

    fn unlimited_limits() -> Limits {
        Limits::new(
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
            usize::MAX,
        )
    }

    fn row_multiplicities<F: FieldBuffer>(
        mat: &MultiplicityMatrix<F>,
        coord: usize,
    ) -> Vec<(u128, usize)> {
        mat.as_view()
            .row(coord)
            .expect("valid row")
            .iter()
            .map(|e| (e.symbol.to_index(), e.multiplicity))
            .collect()
    }

    #[test]
    fn greedy_exact_cost_and_sum_distinction() {
        // Two-symbol row with exact probabilities 0.6 and 0.4.
        let slab = QarySlab::<Gf4>::from_probabilities(&[0.6, 0.4, 0.0, 0.0]).expect("valid");
        let view = slab.as_view();
        let mut scratch = AssignmentScratch::<Gf4>::new();
        let mut out = MultiplicityMatrix::<Gf4>::with_capacity(1, 4).expect("alloc");

        // Under Cost(3): greedy takes (0->1, cost 1) then (1->1, cost 2), then 0->2 needs delta=2 > 1 -> popped!
        let cfg_cost = Config::new(1, Budget::Cost(3), Assignment::Greedy);
        let rep = assign_dense_into(view, cfg_cost, unlimited_limits(), &mut scratch, &mut out)
            .expect("assign");
        assert_eq!(rep.cost(), 2);
        assert_eq!(rep.sum(), 2);
        assert_eq!(rep.nonzero_entries(), 2);
        assert_eq!(rep.active_rows(), 1);
        assert_eq!(rep.maximum_multiplicity(), 1);
        assert_eq!(row_multiplicities(&out, 0), vec![(0, 1), (1, 1)]);

        // Under Sum(4): greedy takes 0->1, 1->1, 0->2, then 0->3 vs 1->2 (0.6/3 == 0.2 == 0.4/2 -> sym 0 wins!).
        let cfg_sum = Config::new(1, Budget::Sum(4), Assignment::Greedy);
        let rep_sum = assign_dense_into(view, cfg_sum, unlimited_limits(), &mut scratch, &mut out)
            .expect("assign");
        assert_eq!(rep_sum.sum(), 4);
        assert_eq!(row_multiplicities(&out, 0), vec![(0, 3), (1, 1)]);
    }

    #[test]
    fn exact_u128_subnormal_and_equal_tie_breaking() {
        // Subnormal values differing by 1 ULP must compare identically to exact rationals, not flush to 0.
        let sub1 = f32::from_bits(1); // 2^-149
        let sub2 = f32::from_bits(2); // 2^-148
        assert_eq!(compare_marginal(sub2, 1, sub1, 0), Ordering::Equal);
        assert_eq!(compare_marginal(sub2, 0, sub1, 0), Ordering::Greater);
        assert_eq!(
            compare_marginal(f32::from_bits(3), 2, sub1, 0),
            Ordering::Equal
        );
        assert_eq!(
            compare_marginal(f32::from_bits(4), 2, sub1, 0),
            Ordering::Greater
        );

        // Equal probabilities across 2 coordinates must break ties by coordinate asc, then sym_idx asc.
        let slab = QarySlab::<Gf4>::from_probabilities(&[
            0.25, 0.25, 0.25, 0.25, // coord 0 (uniform)
            0.25, 0.25, 0.25, 0.25, // coord 1 (uniform)
        ])
        .expect("valid");
        let cfg = Config::new(1, Budget::Sum(3), Assignment::Greedy)
            .with_uniform_rows(UniformRowPolicy::Assign);
        let mut scratch = AssignmentScratch::<Gf4>::new();
        let mut out = MultiplicityMatrix::<Gf4>::with_capacity(2, 8).expect("alloc");
        let rep = assign_dense_into(
            slab.as_view(),
            cfg,
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("assign");
        assert_eq!(rep.sum(), 3);
        assert_eq!(row_multiplicities(&out, 0), vec![(0, 1), (1, 1), (2, 1)]);
        assert_eq!(row_multiplicities(&out, 1), vec![]);
    }

    #[test]
    fn proportional_vs_proportional_fill_and_greedy() {
        // Probabilities [0.9, 0.1] under Cost(2):
        // - Greedy: [1, 1], cost 2.
        // - Proportional: stops at [1, 0], cost 1 (next breakpoint 2/0.9 needs delta=2 > 1).
        // - ProportionalFill: tops up remainder 1 with [1, 1], cost 2.
        let slab = QarySlab::<Gf4>::from_probabilities(&[0.9, 0.1, 0.0, 0.0]).expect("valid");
        let mut scratch = AssignmentScratch::<Gf4>::new();
        let mut out = MultiplicityMatrix::<Gf4>::with_capacity(1, 4).expect("alloc");

        let rep_prop = assign_dense_into(
            slab.as_view(),
            Config::new(1, Budget::Cost(2), Assignment::Proportional),
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("prop");
        assert_eq!(rep_prop.cost(), 1);
        assert_eq!(row_multiplicities(&out, 0), vec![(0, 1)]);

        let rep_fill = assign_dense_into(
            slab.as_view(),
            Config::new(1, Budget::Cost(2), Assignment::ProportionalFill),
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("fill");
        assert_eq!(rep_fill.cost(), 2);
        assert_eq!(row_multiplicities(&out, 0), vec![(0, 1), (1, 1)]);

        // Exact proportional scaling on [0.6, 0.4] under Sum(5) -> [3, 2].
        let slab2 = QarySlab::<Gf4>::from_probabilities(&[0.6, 0.4, 0.0, 0.0]).expect("valid");
        let rep_sum = assign_dense_into(
            slab2.as_view(),
            Config::new(1, Budget::Sum(5), Assignment::Proportional),
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("sum5");
        assert_eq!(rep_sum.sum(), 5);
        assert_eq!(row_multiplicities(&out, 0), vec![(0, 3), (1, 2)]);

        // Proportional with max_multiplicity capping dominant entry under Sum(4).
        let limits_cap = Limits::new(2, 10, 100, 1000, 1000, 100, 100);
        let rep_cap = assign_dense_into(
            slab2.as_view(),
            Config::new(1, Budget::Sum(4), Assignment::Proportional),
            limits_cap,
            &mut scratch,
            &mut out,
        )
        .expect("capped sum4");
        assert_eq!(rep_cap.sum(), 4);
        assert_eq!(row_multiplicities(&out, 0), vec![(0, 2), (1, 2)]);
    }

    #[test]
    fn sparse_equivalence_with_dense_and_retained_lock() {
        // Construct equivalent dense and sparse rows over GF(4) with finite background.
        let ll_dense = [
            0.0_f32, -1.0, -2.0, -2.0, // coord 0: background -2.0 on symbols 2,3
            0.0, 0.0, 0.0, 0.0, // coord 1: uniform
            -1.5, 0.0, -1.5, -1.5, // coord 2: background -1.5 on symbols 0,2,3
        ];
        let slab = QarySlab::<Gf4>::from_log_likelihoods(&ll_dense).expect("valid dense");
        let sparse_entries = [
            SparseSymbol {
                symbol: elem::<Gf4>(1),
                log_likelihood: -1.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(0),
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4>(1),
                log_likelihood: 0.0,
            },
        ];
        let sparse = SparseView::new(
            &[0, 2, 2, 3],
            &sparse_entries,
            &[
                Omitted::Background(-2.0),
                Omitted::Background(0.0),
                Omitted::Background(-1.5),
            ],
        )
        .expect("valid sparse");

        let mut scratch = AssignmentScratch::<Gf4>::new();
        let mut dense_out = MultiplicityMatrix::<Gf4>::with_capacity(3, 12).expect("alloc");
        let mut sparse_out = MultiplicityMatrix::<Gf4>::with_capacity(3, 12).expect("alloc");

        for policy in [UniformRowPolicy::Erase, UniformRowPolicy::Assign] {
            for assignment in [
                Assignment::Greedy,
                Assignment::Proportional,
                Assignment::ProportionalFill,
            ] {
                for budget in [Budget::Sum(7), Budget::Cost(9)] {
                    let cfg = Config::new(1, budget, assignment).with_uniform_rows(policy);
                    let rep_d = assign_dense_into(
                        slab.as_view(),
                        cfg,
                        unlimited_limits(),
                        &mut scratch,
                        &mut dense_out,
                    )
                    .expect("dense");
                    let rep_s = assign_sparse_into(
                        sparse,
                        cfg,
                        unlimited_limits(),
                        &mut scratch,
                        &mut sparse_out,
                    )
                    .expect("sparse");
                    assert_eq!(
                        rep_d, rep_s,
                        "policy={policy:?} assign={assignment:?} budget={budget:?}"
                    );
                    assert_eq!(dense_out, sparse_out);
                }
            }
        }

        // Retained-symbol lock: with retained_symbols(Some(1)), sparse assignment only uses
        // the explicit top-1 symbol (never draws from Omitted::Background), while still normalizing
        // probability mass with the background included!
        let cfg_ret = Config::new(1, Budget::Sum(3), Assignment::Greedy).with_retained_symbols(1);
        let rep_ret = assign_sparse_into(
            sparse,
            cfg_ret,
            unlimited_limits(),
            &mut scratch,
            &mut sparse_out,
        )
        .expect("retained");
        assert_eq!(rep_ret.sum(), 3);
        assert_eq!(row_multiplicities(&sparse_out, 0), vec![(0, 2)]);
        assert_eq!(row_multiplicities(&sparse_out, 1), vec![]);
        assert_eq!(row_multiplicities(&sparse_out, 2), vec![(1, 1)]);
    }

    #[test]
    fn sparse_large_field_background_assigns_without_materializing_q() {
        // Field of order 2^64 with finite background and UniformRowPolicy::Assign.
        let s_hi = Elem::<Gf64Tower>::from_index(1_u128 << 60).expect("valid");
        let entries = [SparseSymbol {
            symbol: s_hi,
            log_likelihood: 0.0,
        }];
        let sparse = SparseView::new(
            &[0, 1, 1],
            &entries,
            &[Omitted::Background(-80.0), Omitted::Background(0.0)],
        )
        .expect("valid");

        let mut scratch = AssignmentScratch::<Gf64Tower>::new();
        let mut out = MultiplicityMatrix::<Gf64Tower>::with_capacity(2, 16).expect("alloc");

        for assignment in [
            Assignment::Greedy,
            Assignment::Proportional,
            Assignment::ProportionalFill,
        ] {
            let cfg = Config::new(1, Budget::Sum(5), assignment)
                .with_uniform_rows(UniformRowPolicy::Assign);
            let rep = assign_sparse_into(sparse, cfg, unlimited_limits(), &mut scratch, &mut out)
                .expect("assign");
            assert_eq!(rep.sum(), 5);
            assert_eq!(row_multiplicities(&out, 0), vec![(1_u128 << 60, 5)]);
            assert_eq!(row_multiplicities(&out, 1), vec![]);
        }

        // Pure uniform row in 2^64 with UniformRowPolicy::Assign assigns lowest canonical omitted symbols.
        let uniform_only =
            SparseView::<Gf64Tower>::new(&[0, 0], &[], &[Omitted::Background(0.0)]).expect("valid");
        for assignment in [
            Assignment::Greedy,
            Assignment::Proportional,
            Assignment::ProportionalFill,
        ] {
            let cfg = Config::new(1, Budget::Sum(3), assignment)
                .with_uniform_rows(UniformRowPolicy::Assign);
            let rep = assign_sparse_into(
                uniform_only,
                cfg,
                unlimited_limits(),
                &mut scratch,
                &mut out,
            )
            .expect("assign");
            assert_eq!(rep.sum(), 3);
            assert_eq!(row_multiplicities(&out, 0), vec![(0, 1), (1, 1), (2, 1)]);
        }
    }

    #[test]
    fn errors_and_transactional_output_preservation() {
        let uniform_slab = QarySlab::<Gf4>::uniform(2).expect("valid");
        let mut scratch = AssignmentScratch::<Gf4>::new();
        let mut out = MultiplicityMatrix::<Gf4>::with_capacity(2, 8).expect("alloc");

        // Seed `out` with known content to prove errors leave `out` untouched.
        let valid_slab =
            QarySlab::<Gf4>::from_probabilities(&[1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0])
                .expect("valid");
        assign_dense_into(
            valid_slab.as_view(),
            Config::new(1, Budget::Sum(2), Assignment::Greedy),
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("seed");
        let snapshot = out.clone();

        // All uniform under Erase -> NoInformation (even with Budget::Sum(0)).
        for budget in [Budget::Sum(0), Budget::Sum(3), Budget::Cost(3)] {
            assert_eq!(
                assign_dense_into(
                    uniform_slab.as_view(),
                    Config::new(1, budget, Assignment::Greedy),
                    unlimited_limits(),
                    &mut scratch,
                    &mut out,
                ),
                Err(Error::NoInformation)
            );
            assert_eq!(out, snapshot);
        }

        // ResourceLimit on constraints.
        let tight_limits = Limits::new(10, 10, 2, 1000, 1000, 100, 100);
        assert_eq!(
            assign_dense_into(
                valid_slab.as_view(),
                Config::new(1, Budget::Sum(4), Assignment::Greedy),
                tight_limits,
                &mut scratch,
                &mut out,
            ),
            Err(Error::ResourceLimit {
                resource: "constraints",
                required: 3,
                limit: 2,
            })
        );
        assert_eq!(out, snapshot);

        // UnsatisfiedAssignmentBudget when max_multiplicity caps achievable sum.
        let mult_cap = Limits::new(1, 10, 100, 1000, 1000, 100, 100);
        for assignment in [
            Assignment::Greedy,
            Assignment::Proportional,
            Assignment::ProportionalFill,
        ] {
            assert_eq!(
                assign_dense_into(
                    valid_slab.as_view(),
                    Config::new(1, Budget::Sum(5), assignment),
                    mult_cap,
                    &mut scratch,
                    &mut out,
                ),
                Err(Error::UnsatisfiedAssignmentBudget {
                    requested: 5,
                    assigned: 3,
                })
            );
            assert_eq!(out, snapshot);
        }

        // UnsatisfiedAssignmentBudget when max_multiplicity == 0 and Cost > 0.
        let zero_cap = Limits::new(0, 10, 100, 1000, 1000, 100, 100);
        assert_eq!(
            assign_dense_into(
                valid_slab.as_view(),
                Config::new(1, Budget::Cost(4), Assignment::Greedy),
                zero_cap,
                &mut scratch,
                &mut out,
            ),
            Err(Error::UnsatisfiedAssignmentBudget {
                requested: 4,
                assigned: 0,
            })
        );
        assert_eq!(out, snapshot);
    }

    #[test]
    fn report_for_view_and_zero_alloc_warmup_reuse() {
        let slab1 = QarySlab::<F5>::from_probabilities(&[
            0.7, 0.2, 0.1, 0.0, 0.0, // coord 0
            0.5, 0.3, 0.2, 0.0, 0.0, // coord 1
            0.2, 0.2, 0.2, 0.2, 0.2, // coord 2 (uniform)
        ])
        .expect("valid");
        let slab2 = QarySlab::<F5>::from_probabilities(&[
            0.1, 0.6, 0.2, 0.1, 0.0, // coord 0
            0.4, 0.4, 0.2, 0.0, 0.0, // coord 1
            0.8, 0.1, 0.1, 0.0, 0.0, // coord 2
        ])
        .expect("valid");

        let mut scratch = AssignmentScratch::<F5>::new();
        let mut out = MultiplicityMatrix::<F5>::with_capacity(3, 15).expect("alloc");
        let cfg = Config::new(2, Budget::Sum(8), Assignment::ProportionalFill);

        // Warm up with both frames (and also warm normal-basis GF(4) separately).
        let _ = assign_dense_into(
            slab1.as_view(),
            cfg,
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("warm1");
        let _ = assign_dense_into(
            slab2.as_view(),
            cfg,
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("warm2");

        let probs_ptr = scratch.probs.as_ptr();
        let probs_cap = scratch.probs.capacity();
        let entries_ptr = scratch.entries.as_ptr();
        let entries_cap = scratch.entries.capacity();
        let heap_ptr = scratch.heap.as_ptr();
        let heap_cap = scratch.heap.capacity();
        let out_cap = out.capacity();

        let rep1 = assign_dense_into(
            slab1.as_view(),
            cfg,
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("steady1");
        let rep2 = assign_dense_into(
            slab2.as_view(),
            cfg,
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("steady2");

        assert_eq!(scratch.probs.as_ptr(), probs_ptr);
        assert_eq!(scratch.probs.capacity(), probs_cap);
        assert_eq!(scratch.entries.as_ptr(), entries_ptr);
        assert_eq!(scratch.entries.capacity(), entries_cap);
        assert_eq!(scratch.heap.as_ptr(), heap_ptr);
        assert_eq!(scratch.heap.capacity(), heap_cap);
        assert_eq!(out.capacity(), out_cap);

        assert_eq!(report_for_view(out.as_view()), rep2);
        assert_eq!(rep1.sum(), 8);
        assert_eq!(rep2.sum(), 8);

        // Verify normal-basis symbol ordering uses canonical FieldElem::to_index().
        let norm_entries = [
            SparseSymbol {
                symbol: Elem::<Gf4Normal>::ONE, // to_index() == 3
                log_likelihood: 0.0,
            },
            SparseSymbol {
                symbol: elem::<Gf4Normal>(1),
                log_likelihood: 0.0,
            },
        ];
        let norm_sparse =
            SparseView::new(&[0, 2], &norm_entries, &[Omitted::Impossible]).expect("valid");
        let mut norm_scratch = AssignmentScratch::<Gf4Normal>::new();
        let mut norm_out = MultiplicityMatrix::<Gf4Normal>::with_capacity(1, 4).expect("alloc");
        let norm_rep = assign_sparse_into(
            norm_sparse,
            Config::new(1, Budget::Sum(3), Assignment::Greedy),
            unlimited_limits(),
            &mut norm_scratch,
            &mut norm_out,
        )
        .expect("norm");
        assert_eq!(report_for_view(norm_out.as_view()), norm_rep);
        assert_eq!(row_multiplicities(&norm_out, 0), vec![(1, 2), (3, 1)]);
    }

    #[test]
    fn proportional_large_scale_and_background_tie_splitting() {
        // Large multiplicity test checking exact Phase A + Phase B scaling.
        let slab = QarySlab::<Gf4>::from_probabilities(&[0.5, 0.25, 0.25, 0.0]).expect("valid");
        let mut scratch = AssignmentScratch::<Gf4>::new();
        let mut out = MultiplicityMatrix::<Gf4>::with_capacity(1, 4).expect("alloc");

        let rep_large = assign_dense_into(
            slab.as_view(),
            Config::new(1, Budget::Sum(100_000), Assignment::Proportional),
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("large sum");
        assert_eq!(rep_large.sum(), 100_000);
        assert_eq!(
            row_multiplicities(&out, 0),
            vec![(0, 50_000), (1, 25_000), (2, 25_000)]
        );

        // Sparse uniform row with explicit symbol at index 2 and Background(0.0):
        // check both L_group == 0 tie-splitting (Sum(3)) and L_group >= 1 tie-splitting (Sum(5)).
        let entries = [SparseSymbol {
            symbol: elem::<Gf4>(2),
            log_likelihood: 0.0,
        }];
        let sparse =
            SparseView::new(&[0, 1], &entries, &[Omitted::Background(0.0)]).expect("valid");
        for assignment in [
            Assignment::Greedy,
            Assignment::Proportional,
            Assignment::ProportionalFill,
        ] {
            let rep3 = assign_sparse_into(
                sparse,
                Config::new(1, Budget::Sum(3), assignment)
                    .with_uniform_rows(UniformRowPolicy::Assign),
                unlimited_limits(),
                &mut scratch,
                &mut out,
            )
            .expect("sum3");
            assert_eq!(rep3.sum(), 3);
            assert_eq!(row_multiplicities(&out, 0), vec![(0, 1), (1, 1), (2, 1)]);

            let rep5 = assign_sparse_into(
                sparse,
                Config::new(1, Budget::Sum(5), assignment)
                    .with_uniform_rows(UniformRowPolicy::Assign),
                unlimited_limits(),
                &mut scratch,
                &mut out,
            )
            .expect("sum5");
            assert_eq!(rep5.sum(), 5);
            assert_eq!(
                row_multiplicities(&out, 0),
                vec![(0, 2), (1, 1), (2, 1), (3, 1)]
            );
        }

        // Zero budget on informative input produces empty valid matrix (and clears prior output).
        let rep0 = assign_sparse_into(
            sparse,
            Config::new(1, Budget::Cost(0), Assignment::Greedy)
                .with_uniform_rows(UniformRowPolicy::Assign),
            unlimited_limits(),
            &mut scratch,
            &mut out,
        )
        .expect("zero budget");
        assert_eq!(rep0, AssignmentReport::new(0, 0, 0, 0, 0));
        assert_eq!(row_multiplicities(&out, 0), vec![]);
    }

    #[test]
    fn dense_lazy_greedy_matches_eager_across_multi_symbol_expansion_and_caps() {
        // 3 rows over GF(4) where row 0 expands ALL 4 symbols (triggers ReadySecond -> NeedSort -> Sorted),
        // row 1 has a 3-way tie, and row 2 is uniform.
        let probs = [
            0.31_f32, 0.29, 0.25, 0.15, // row 0: distinct strictly descending
            0.30, 0.30, 0.30, 0.10, // row 1: 3-way tie
            0.25, 0.25, 0.25, 0.25, // row 2: uniform
        ];
        let slab = QarySlab::<Gf4>::from_probabilities(&probs).expect("valid");
        let mut lazy_scratch = AssignmentScratch::<Gf4>::new();
        let mut eager_scratch = AssignmentScratch::<Gf4>::new();
        let mut lazy_out = MultiplicityMatrix::<Gf4>::with_capacity(3, 12).expect("alloc");
        let mut eager_out = MultiplicityMatrix::<Gf4>::with_capacity(3, 12).expect("alloc");

        for policy in [UniformRowPolicy::Erase, UniformRowPolicy::Assign] {
            for retained in [None, Some(1), Some(2), Some(3), Some(4)] {
                for budget in [Budget::Sum(10), Budget::Cost(12), Budget::Cost(3)] {
                    let mut cfg =
                        Config::new(1, budget, Assignment::Greedy).with_uniform_rows(policy);
                    if let Some(k) = retained {
                        cfg = cfg.with_retained_symbols(k);
                    }
                    let limits = Limits::new(3, 16, 1000, 10_000, 10_000, 1000, 1000);
                    let res_lazy = assign_dense_into(
                        slab.as_view(),
                        cfg,
                        limits,
                        &mut lazy_scratch,
                        &mut lazy_out,
                    );

                    // Compare directly against the eager `collect_dense` + `run_greedy` reference.
                    eager_scratch.reset();
                    collect_dense(slab.as_view(), cfg, &mut eager_scratch).expect("eager collect");
                    let res_eager =
                        finish_assignment(3, cfg, limits, None, &mut eager_scratch, &mut eager_out);

                    assert_eq!(
                        res_lazy, res_eager,
                        "policy={policy:?} retained={retained:?} budget={budget:?}"
                    );
                    if res_lazy.is_ok() {
                        assert_eq!(lazy_out, eager_out);
                    }
                }
            }
        }
    }
}
