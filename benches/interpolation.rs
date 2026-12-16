//! Calibration benchmarks (`internals`) comparing interpolation routes across
//! lengths, rates, multiplicities, KV budgets, and nonuniform `Interpolator`.

#![forbid(unsafe_code)]

use core::time::Duration;
use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{self, BinaryField};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::gs::{self, CandidateOrder, Selection};
use gs_engine::internals::{
    InterpolationRoute, decode_gs_with_route, decode_kv_sparse_with_route, interpolate_with_route,
    verify_hasse_rows,
};
use gs_engine::interpolation::{Interpolator, MatrixView, Multiplicity};
use gs_engine::kv::{self, Assignment, Budget, Config, Omitted, SparseSymbol, SparseView};
use gs_engine::params::{GsParams, InterpolationBounds, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::{BivariatePolynomial, Polynomial};

type Gf8B = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;

fn calib_limits() -> Limits {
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

fn configure_calibration_group(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(150));
    group.measurement_time(Duration::from_millis(400));
}

fn gs_calibration<F: FieldBuffer + BinaryField>(c: &mut Criterion) {
    eprintln!(
        "interpolation/gs_routes: backend={:?}",
        fgf::backend_for::<F>()
    );
    let limits = calib_limits();
    let lengths = [15usize, 31, 63, 127, 255];
    let rates = [("r1_4", 1usize, 4usize), ("r1_2", 1, 2), ("r3_4", 3, 4)];
    let routes = [
        ("koetter", InterpolationRoute::Koetter),
        ("module", InterpolationRoute::Module),
        ("uniform_reencode", InterpolationRoute::UniformReencode),
    ];

    let mut group = c.benchmark_group("interpolation/gs_routes");
    configure_calibration_group(&mut group);

    for &n in &lengths {
        let points = arbitrary_points::<F>(n, 1);
        for &(rate_label, num, den) in &rates {
            let k = ((n * num) / den).max(1);
            let msg = deterministic_message::<F>(k, 0xC0DE_0001 ^ (n as u64));
            let codeword: Vec<Elem<F>> = points.iter().map(|&x| msg.evaluate(x)).collect();

            for s in 1usize..=4 {
                let constraints = n * s * (s + 1) / 2;
                let bounds =
                    InterpolationBounds::for_cost(k - 1, constraints, limits.max_y_degree())
                        .expect("feasible calibration bounds");
                let d = bounds.weighted_degree();
                let radius = n.saturating_sub(d / s + 1);
                let params =
                    GsParams::new(n, k, radius, s, bounds.y_degree(), d, limits).expect("params");
                let domain = EvaluationDomain::<F>::arbitrary(points.clone()).expect("domain");
                let decoder = gs::Decoder::new_binary(domain, params, limits)
                    .expect("decoder")
                    .with_selection(Selection::WithinRadius)
                    .with_candidate_order(CandidateOrder::Canonical);

                let mut received = codeword.clone();
                for cell in received.iter_mut().take(radius.min(n)) {
                    *cell = cell.add(Elem::<F>::ONE);
                }

                let mut ws = decoder.workspace().expect("ws");
                let mut list = decoder.candidate_list().expect("list");
                for &(route_label, route) in &routes {
                    decode_gs_with_route(&decoder, &received, &mut ws, &mut list, route)
                        .expect("warmup gs route");
                    let id = format!("n{n}/{rate_label}/s{s}/{route_label}");
                    group.bench_function(id, |b| {
                        b.iter(|| {
                            let rep = decode_gs_with_route(
                                &decoder,
                                black_box(&received),
                                &mut ws,
                                &mut list,
                                route,
                            )
                            .expect("gs route");
                            black_box(rep);
                        });
                    });
                }
            }
        }
    }
    group.finish();
}

fn kv_calibration<F: FieldBuffer + BinaryField>(c: &mut Criterion) {
    eprintln!(
        "interpolation/kv_routes: backend={:?}",
        fgf::backend_for::<F>()
    );
    let limits = calib_limits();
    let lengths = [15usize, 31, 63, 127, 255];
    let rates = [("r1_2", 1usize, 2usize), ("r3_4", 3, 4)];
    let budgets = [16usize, 48, 128, 512];
    let routes = [
        ("koetter", InterpolationRoute::Koetter),
        ("module", InterpolationRoute::Module),
        ("factored_reencode", InterpolationRoute::FactoredKvReencode),
    ];

    let mut group = c.benchmark_group("interpolation/kv_routes");
    configure_calibration_group(&mut group);

    for &n in &lengths {
        let points = arbitrary_points::<F>(n, 1);
        for &(rate_label, num, den) in &rates {
            let k = ((n * num) / den).max(1);
            let msg = deterministic_message::<F>(k, 0x50F7_0001 ^ (n as u64));

            let mut offsets = Vec::with_capacity(n + 1);
            offsets.push(0);
            let mut entries = Vec::with_capacity(n * 2);
            let omitted = vec![Omitted::Background(-8.0); n];
            let noisy = (n / 8).max(1);
            for (coord, &x) in points.iter().enumerate() {
                let sym = msg.evaluate(x);
                let alt_idx = (sym.to_index() + 1) % F::ORDER;
                let alt = Elem::<F>::from_index(alt_idx).expect("alt");
                if coord < noisy {
                    entries.push(SparseSymbol {
                        symbol: sym,
                        log_likelihood: -0.25,
                    });
                    entries.push(SparseSymbol {
                        symbol: alt,
                        log_likelihood: 0.0,
                    });
                } else {
                    entries.push(SparseSymbol {
                        symbol: sym,
                        log_likelihood: 0.0,
                    });
                    entries.push(SparseSymbol {
                        symbol: alt,
                        log_likelihood: -4.0,
                    });
                }
                offsets.push(entries.len());
            }
            let sparse = SparseView::<F>::new(&offsets, &entries, &omitted).expect("sparse view");

            for &budget_cost in &budgets {
                let domain = EvaluationDomain::<F>::arbitrary(points.clone()).expect("domain");
                let config = Config::new(k, Budget::Cost(budget_cost), Assignment::Greedy);
                let decoder = kv::Decoder::new_binary(domain, config, limits).expect("kv decoder");
                let mut ws = decoder.workspace().expect("ws");
                let mut list = decoder.candidate_list().expect("list");

                for &(route_label, route) in &routes {
                    decode_kv_sparse_with_route(&decoder, sparse, &mut ws, &mut list, route)
                        .expect("warmup kv route");
                    let id = format!("n{n}/{rate_label}/C{budget_cost}/{route_label}");
                    group.bench_function(id, |b| {
                        b.iter(|| {
                            let rep = decode_kv_sparse_with_route(
                                &decoder,
                                black_box(sparse),
                                &mut ws,
                                &mut list,
                                route,
                            )
                            .expect("kv route");
                            black_box(rep);
                        });
                    });
                }
            }
        }
    }
    group.finish();
}

fn nonuniform_interpolator_calibration<F: FieldBuffer + BinaryField>(c: &mut Criterion) {
    eprintln!(
        "interpolation/interpolator: backend={:?}",
        fgf::backend_for::<F>()
    );
    let limits = calib_limits();
    let lengths = [15usize, 31, 63, 127, 255];
    let routes = [
        ("koetter", InterpolationRoute::Koetter),
        ("module", InterpolationRoute::Module),
    ];

    let mut group = c.benchmark_group("interpolation/interpolator");
    configure_calibration_group(&mut group);

    for &n in &lengths {
        let k = (n / 2).max(1);
        let points = arbitrary_points::<F>(n, 1);
        let domain = EvaluationDomain::<F>::arbitrary(points).expect("domain");
        let interp = Interpolator::new_binary(domain, limits).expect("interpolator");

        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        let mut entries = Vec::with_capacity(n * 2);
        for coord in 0..n {
            let s0 = Elem::<F>::from_index((coord as u128 * 7 + 1) % F::ORDER).unwrap();
            if coord % 3 == 0 {
                let s1 = Elem::<F>::from_index((coord as u128 * 13 + 5) % F::ORDER).unwrap();
                let mut row = vec![
                    Multiplicity {
                        symbol: s0,
                        multiplicity: 2,
                    },
                    Multiplicity {
                        symbol: s1,
                        multiplicity: 1,
                    },
                ];
                row.sort_by_key(|entry| entry.symbol.to_index());
                row.dedup_by_key(|entry| entry.symbol.to_index());
                entries.extend_from_slice(&row);
            } else {
                entries.push(Multiplicity {
                    symbol: s0,
                    multiplicity: 1 + (coord % 2),
                });
            }
            offsets.push(entries.len());
        }

        let matrix = MatrixView::<F>::new(&offsets, &entries).expect("matrix view");
        let bounds = InterpolationBounds::for_cost(k - 1, matrix.cost(), limits.max_y_degree())
            .expect("bounds");
        let mut ws = interp.workspace().expect("ws");
        let mut poly = BivariatePolynomial::zero();

        for &(route_label, route) in &routes {
            interpolate_with_route(&interp, matrix, bounds, &mut ws, &mut poly, route)
                .expect("warmup interpolator");
            assert!(
                verify_hasse_rows(poly.y_coefficients(), interp.points(), matrix)
                    .expect("hasse verify")
            );

            let id = format!("n{n}_k{k}_C{}/{route_label}", matrix.cost());
            group.bench_function(id, |b| {
                b.iter(|| {
                    let rep = interpolate_with_route(
                        &interp,
                        black_box(matrix),
                        bounds,
                        &mut ws,
                        &mut poly,
                        route,
                    )
                    .expect("interpolate");
                    black_box(rep);
                });
            });
        }
    }
    group.finish();
}

fn interpolation_benches(c: &mut Criterion) {
    gs_calibration::<Gf8B>(c);
    kv_calibration::<Gf8B>(c);
    nonuniform_interpolator_calibration::<Gf8B>(c);
}

criterion_group!(benches, interpolation_benches);
criterion_main!(benches);
