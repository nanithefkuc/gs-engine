//! Public soft-decision Kötter–Vardy (`kv::Decoder`) benchmarks.

#![forbid(unsafe_code)]

use std::hint::black_box;

use butterfly_fft::ntt::NttPlan;
use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{self, BinaryField};
use fgf::prime::Goldilocks;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::kv::{Assignment, Budget, Config, Decoder, Omitted, SparseSymbol, SparseView};
use gs_engine::params::Limits;
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;
use softmetric::qary::QaryView;

type Gf2p4 = FiniteField<2, 4, binary::Polynomial<0x13>>;
type Gf8B = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;

fn bench_limits() -> Limits {
    Limits::new(32, 64, 100_000, usize::MAX, usize::MAX, 1_000_000, 128)
}

fn deterministic_message<F: FieldBuffer>(dimension: usize, mut seed: u64) -> Polynomial<F> {
    let mut coeffs = Vec::with_capacity(dimension);
    for _ in 0..dimension {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let idx = (seed as u128) % F::ORDER;
        coeffs.push(Elem::<F>::from_index(idx).expect("index < field order"));
    }
    Polynomial::from_coefficients(&coeffs).expect("valid message polynomial")
}

fn arbitrary_points<F: FieldBuffer>(n: usize, start: u128) -> Vec<Elem<F>> {
    (0..n)
        .map(|i| Elem::<F>::from_index(start + i as u128).expect("point fits field order"))
        .collect()
}

struct SoftFixtures<F: FieldBuffer> {
    dense_ll: Vec<f32>,
    offsets: Vec<usize>,
    entries: Vec<SparseSymbol<F>>,
    omitted: Vec<Omitted>,
}

fn build_soft_fixtures<F: FieldBuffer>(
    points: &[Elem<F>],
    msg: &Polynomial<F>,
    noisy_coords: usize,
    include_dense: bool,
) -> SoftFixtures<F> {
    let order = usize::try_from(F::ORDER).unwrap_or(0);
    let n = points.len();
    let mut dense_ll = if include_dense {
        vec![-8.0_f32; n * order]
    } else {
        Vec::new()
    };
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0);
    let mut entries = Vec::with_capacity(n * 2);
    let mut omitted = Vec::with_capacity(n);

    for (coord, &point) in points.iter().enumerate() {
        let sym = msg.evaluate(point);
        let sym_idx = sym.to_index();
        let alt_idx = (sym_idx + 1) % F::ORDER;
        let alt_sym = Elem::<F>::from_index(alt_idx).expect("alt fits field order");

        if coord < noisy_coords {
            if include_dense {
                let row = &mut dense_ll[coord * order..(coord + 1) * order];
                row[usize::try_from(alt_idx).expect("usize")] = 0.0;
                row[usize::try_from(sym_idx).expect("usize")] = -0.25;
            }
            entries.push(SparseSymbol {
                symbol: sym,
                log_likelihood: -0.25,
            });
            entries.push(SparseSymbol {
                symbol: alt_sym,
                log_likelihood: 0.0,
            });
        } else {
            if include_dense {
                let row = &mut dense_ll[coord * order..(coord + 1) * order];
                row[usize::try_from(sym_idx).expect("usize")] = 0.0;
                row[usize::try_from(alt_idx).expect("usize")] = -4.0;
            }
            entries.push(SparseSymbol {
                symbol: sym,
                log_likelihood: 0.0,
            });
            entries.push(SparseSymbol {
                symbol: alt_sym,
                log_likelihood: -4.0,
            });
        }
        omitted.push(if include_dense {
            Omitted::Background(-8.0)
        } else {
            Omitted::Impossible
        });
        offsets.push(entries.len());
    }

    SoftFixtures {
        dense_ll,
        offsets,
        entries,
        omitted,
    }
}

fn bench_binary_dense_and_sparse<F: FieldBuffer + BinaryField>(
    c: &mut Criterion,
    field_label: &str,
    n: usize,
    k: usize,
    budget_cost: usize,
    noisy_coords: usize,
    seed: u64,
) {
    let limits = bench_limits();
    let domain = EvaluationDomain::<F>::arbitrary(arbitrary_points::<F>(n, 1)).expect("domain");
    let config = Config::new(k, Budget::Cost(budget_cost), Assignment::Greedy);
    let decoder = Decoder::new_binary(domain, config, limits).expect("binary KV decoder");

    let msg = deterministic_message::<F>(k, seed);
    let fixtures = build_soft_fixtures(decoder.points(), &msg, noisy_coords, true);
    let qary = QaryView::<F>::from_normalized(&fixtures.dense_ll).expect("valid dense view");
    let sparse = SparseView::<F>::new(&fixtures.offsets, &fixtures.entries, &fixtures.omitted)
        .expect("valid sparse view");

    let mut ws = decoder.workspace().expect("workspace");
    let mut matrix = decoder.multiplicity_matrix().expect("matrix");
    let mut output = decoder.candidate_list().expect("candidate list");

    let assign_rep = decoder
        .assign_into(qary, &mut ws, &mut matrix)
        .expect("warmup assign");
    assert!(assign_rep.cost() > 0);
    let dense_rep = decoder
        .decode_into(qary, &mut ws, &mut output)
        .expect("warmup dense decode");
    assert!(
        dense_rep.candidates() >= 1 && output.iter().any(|cand| cand.polynomial() == &msg),
        "kv/{field_label}/rs_{n}_{k}: dense warmup failed to recover planted message"
    );
    let sparse_rep = decoder
        .decode_sparse_into(sparse, &mut ws, &mut output)
        .expect("warmup sparse decode");
    assert!(
        sparse_rep.candidates() >= 1 && output.iter().any(|cand| cand.polynomial() == &msg),
        "kv/{field_label}/rs_{n}_{k}: sparse warmup failed to recover planted message"
    );

    eprintln!(
        "kv/{field_label}/rs_{n}_{k}_c{budget_cost}: backend={:?} cost={} l={} D={}",
        fgf::backend_for::<F>(),
        sparse_rep.assignment().cost(),
        sparse_rep.bounds().y_degree(),
        sparse_rep.bounds().weighted_degree(),
    );

    let mut group = c.benchmark_group(format!("kv/{field_label}/rs_{n}_{k}_c{budget_cost}"));
    group.bench_function("assign_into", |b| {
        b.iter(|| {
            let rep = decoder
                .assign_into(black_box(qary), &mut ws, &mut matrix)
                .expect("assign");
            black_box(rep);
        });
    });
    group.bench_function("decode_into", |b| {
        b.iter(|| {
            let rep = decoder
                .decode_into(black_box(qary), &mut ws, &mut output)
                .expect("decode");
            black_box(rep);
        });
    });
    group.bench_function("decode_sparse_into", |b| {
        b.iter(|| {
            let rep = decoder
                .decode_sparse_into(black_box(sparse), &mut ws, &mut output)
                .expect("decode sparse");
            black_box(rep);
        });
    });
    group.finish();
}

fn bench_goldilocks_sparse(
    c: &mut Criterion,
    n: usize,
    k: usize,
    budget_cost: usize,
    noisy_coords: usize,
    seed: u64,
) {
    let limits = bench_limits();
    let plan = NttPlan::<Goldilocks>::new(n);
    let shift = Elem::<Goldilocks>::from_raw(7);
    let config = Config::new(k, Budget::Cost(budget_cost), Assignment::Greedy);
    let decoder = Decoder::new_ntt(plan, shift, config, limits).expect("ntt KV decoder");

    let msg = deterministic_message::<Goldilocks>(k, seed);
    let fixtures = build_soft_fixtures(decoder.points(), &msg, noisy_coords, false);
    let sparse =
        SparseView::<Goldilocks>::new(&fixtures.offsets, &fixtures.entries, &fixtures.omitted)
            .expect("valid sparse view");

    let mut ws = decoder.workspace().expect("workspace");
    let mut matrix = decoder.multiplicity_matrix().expect("matrix");
    let mut output = decoder.candidate_list().expect("candidate list");

    let assign_rep = decoder
        .assign_sparse_into(sparse, &mut ws, &mut matrix)
        .expect("warmup assign sparse");
    assert!(assign_rep.cost() > 0);
    let sparse_rep = decoder
        .decode_sparse_into(sparse, &mut ws, &mut output)
        .expect("warmup decode sparse");
    assert!(
        sparse_rep.candidates() >= 1 && output.iter().any(|cand| cand.polynomial() == &msg),
        "kv/goldilocks_ntt/rs_{n}_{k}: sparse warmup failed to recover planted message"
    );

    eprintln!(
        "kv/goldilocks_ntt/rs_{n}_{k}_c{budget_cost}: backend={:?} cost={} l={} D={}",
        fgf::backend_for::<Goldilocks>(),
        sparse_rep.assignment().cost(),
        sparse_rep.bounds().y_degree(),
        sparse_rep.bounds().weighted_degree(),
    );

    let mut group = c.benchmark_group(format!("kv/goldilocks_ntt/rs_{n}_{k}_c{budget_cost}"));
    group.bench_function("assign_sparse_into", |b| {
        b.iter(|| {
            let rep = decoder
                .assign_sparse_into(black_box(sparse), &mut ws, &mut matrix)
                .expect("assign sparse");
            black_box(rep);
        });
    });
    group.bench_function("decode_sparse_into", |b| {
        b.iter(|| {
            let rep = decoder
                .decode_sparse_into(black_box(sparse), &mut ws, &mut output)
                .expect("decode sparse");
            black_box(rep);
        });
    });
    group.finish();
}

fn kv_benches(c: &mut Criterion) {
    bench_binary_dense_and_sparse::<Gf2p4>(c, "gf16_gf2p4", 15, 7, 60, 4, 0xB007_0001);
    bench_binary_dense_and_sparse::<Gf8B>(c, "gf8", 15, 7, 60, 4, 0xB007_0002);
    bench_binary_dense_and_sparse::<Gf8B>(c, "gf8", 63, 31, 250, 12, 0xB007_0003);
    bench_binary_dense_and_sparse::<Gf8B>(c, "gf8", 255, 223, 512, 6, 0xB007_0004);
    bench_goldilocks_sparse(c, 64, 32, 250, 12, 0xB007_0005);
}

criterion_group!(benches, kv_benches);
criterion_main!(benches);
