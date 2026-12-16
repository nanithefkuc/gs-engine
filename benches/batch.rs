//! Sequential vs parallel batch decoding benchmarks for `gs::Decoder` and `kv::Decoder`.

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fgf::binary::{self, BinaryField};
use fgf::extension::Extension;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::error::Error;
use gs_engine::gs::{self, CandidateOrder, Selection};
use gs_engine::kv::{self, Assignment, Budget, Config};
use gs_engine::list::CandidateList;
use gs_engine::params::{GsParams, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;
use softmetric::qary::QaryView;

type Gf8B = FiniteField<2, 8, binary::Polynomial<{ binary::AES }>>;
type Gf16 = FiniteField<2, 16, Extension<binary::Rijndael16, 2>>;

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

fn corrupt_codeword<F: FieldBuffer>(
    points: &[Elem<F>],
    msg: &Polynomial<F>,
    errors: usize,
    offset: usize,
) -> Vec<Elem<F>> {
    let n = points.len();
    let mut received: Vec<Elem<F>> = points.iter().map(|&x| msg.evaluate(x)).collect();
    if let Some(quot) = n.checked_div(errors) {
        let step = quot.max(1);
        for i in 0..errors {
            let pos = (offset + i * step) % n;
            received[pos] = received[pos].add(Elem::<F>::ONE);
        }
    }
    received
}

fn bench_gs_batch<F: FieldBuffer + BinaryField + Send + Sync>(
    c: &mut Criterion,
    case_label: &str,
    decoder: &gs::Decoder<F>,
    dimension: usize,
    errors: usize,
    batch_size: usize,
    seed: u64,
) {
    let msgs: Vec<Polynomial<F>> = (0..batch_size)
        .map(|i| deterministic_message::<F>(dimension, seed.wrapping_add(i as u64)))
        .collect();
    let frames: Vec<Vec<Elem<F>>> = msgs
        .iter()
        .enumerate()
        .map(|(i, msg)| corrupt_codeword(decoder.points(), msg, errors, i))
        .collect();
    let input_refs: Vec<&[Elem<F>]> = frames.iter().map(Vec::as_slice).collect();
    let mut workspaces: Vec<gs::Workspace<F>> = (0..batch_size)
        .map(|_| decoder.workspace().expect("workspace"))
        .collect();
    let mut outputs: Vec<CandidateList<F>> = (0..batch_size)
        .map(|_| decoder.candidate_list().expect("candidate list"))
        .collect();
    let mut results: Vec<Result<gs::Report, Error>> =
        (0..batch_size).map(|_| Err(Error::NoInformation)).collect();

    decoder.decode_batch_into(&input_refs, &mut workspaces, &mut outputs, &mut results);
    for (idx, (res, out)) in results.iter().zip(outputs.iter()).enumerate() {
        let rep = res.as_ref().expect("warmup batch item");
        assert!(
            rep.candidates() >= 1 && out.iter().any(|cand| cand.polynomial() == &msgs[idx]),
            "batch/gs/{case_label}/b{batch_size}: frame {idx} failed warmup recovery"
        );
    }

    eprintln!(
        "batch/gs/{case_label}/b{batch_size}: backend={:?}",
        fgf::backend_for::<F>()
    );

    let mut group = c.benchmark_group(format!("batch/gs/{case_label}/b{batch_size}"));
    group.throughput(Throughput::Elements(batch_size as u64));
    group.bench_function("seq", |b| {
        b.iter(|| {
            decoder.decode_batch_into(
                black_box(&input_refs),
                &mut workspaces,
                &mut outputs,
                &mut results,
            );
            black_box(&results);
        });
    });

    #[cfg(feature = "parallel")]
    {
        decoder.decode_batch_par_into(&input_refs, &mut workspaces, &mut outputs, &mut results);
        for (idx, (res, out)) in results.iter().zip(outputs.iter()).enumerate() {
            let rep = res.as_ref().expect("warmup parallel batch item");
            assert!(
                rep.candidates() >= 1 && out.iter().any(|cand| cand.polynomial() == &msgs[idx]),
                "batch/gs/{case_label}/b{batch_size}: parallel frame {idx} failed warmup"
            );
        }
        group.bench_function("par", |b| {
            b.iter(|| {
                decoder.decode_batch_par_into(
                    black_box(&input_refs),
                    &mut workspaces,
                    &mut outputs,
                    &mut results,
                );
                black_box(&results);
            });
        });
    }
    group.finish();
}

fn bench_kv_batch<F: FieldBuffer + BinaryField + Send + Sync>(
    c: &mut Criterion,
    case_label: &str,
    decoder: &kv::Decoder<F>,
    dimension: usize,
    noisy_coords: usize,
    batch_size: usize,
    seed: u64,
) {
    let order = usize::try_from(F::ORDER).expect("field order fits usize");
    let n = decoder.points().len();
    let msgs: Vec<Polynomial<F>> = (0..batch_size)
        .map(|i| deterministic_message::<F>(dimension, seed.wrapping_add(i as u64)))
        .collect();

    let slabs: Vec<Vec<f32>> = msgs
        .iter()
        .enumerate()
        .map(|(frame_idx, msg)| {
            let mut dense = vec![-8.0_f32; n * order];
            for (coord, &point) in decoder.points().iter().enumerate() {
                let sym = msg.evaluate(point);
                let sym_idx = usize::try_from(sym.to_index()).expect("usize");
                let alt_idx = (sym_idx + 1) % order;
                let row = &mut dense[coord * order..(coord + 1) * order];
                if (coord + frame_idx) % n < noisy_coords {
                    row[alt_idx] = 0.0;
                    row[sym_idx] = -0.25;
                } else {
                    row[sym_idx] = 0.0;
                    row[alt_idx] = -4.0;
                }
            }
            dense
        })
        .collect();
    let views: Vec<QaryView<'_, F>> = slabs
        .iter()
        .map(|buf| QaryView::<F>::from_normalized(buf).expect("valid qary view"))
        .collect();

    let mut workspaces: Vec<kv::Workspace<F>> = (0..batch_size)
        .map(|_| decoder.workspace().expect("workspace"))
        .collect();
    let mut outputs: Vec<CandidateList<F>> = (0..batch_size)
        .map(|_| decoder.candidate_list().expect("candidate list"))
        .collect();
    let mut results: Vec<Result<kv::Report, Error>> =
        (0..batch_size).map(|_| Err(Error::NoInformation)).collect();

    decoder.decode_batch_into(&views, &mut workspaces, &mut outputs, &mut results);
    for (idx, (res, out)) in results.iter().zip(outputs.iter()).enumerate() {
        let rep = res.as_ref().expect("warmup kv batch item");
        assert!(
            rep.candidates() >= 1 && out.iter().any(|cand| cand.polynomial() == &msgs[idx]),
            "batch/kv/{case_label}/b{batch_size}: frame {idx} failed warmup recovery"
        );
    }

    eprintln!(
        "batch/kv/{case_label}/b{batch_size}: backend={:?}",
        fgf::backend_for::<F>()
    );

    let mut group = c.benchmark_group(format!("batch/kv/{case_label}/b{batch_size}"));
    group.throughput(Throughput::Elements(batch_size as u64));
    group.bench_function("seq", |b| {
        b.iter(|| {
            decoder.decode_batch_into(
                black_box(&views),
                &mut workspaces,
                &mut outputs,
                &mut results,
            );
            black_box(&results);
        });
    });

    #[cfg(feature = "parallel")]
    {
        decoder.decode_batch_par_into(&views, &mut workspaces, &mut outputs, &mut results);
        for (idx, (res, out)) in results.iter().zip(outputs.iter()).enumerate() {
            let rep = res.as_ref().expect("warmup kv parallel batch item");
            assert!(
                rep.candidates() >= 1 && out.iter().any(|cand| cand.polynomial() == &msgs[idx]),
                "batch/kv/{case_label}/b{batch_size}: parallel frame {idx} failed warmup"
            );
        }
        group.bench_function("par", |b| {
            b.iter(|| {
                decoder.decode_batch_par_into(
                    black_box(&views),
                    &mut workspaces,
                    &mut outputs,
                    &mut results,
                );
                black_box(&results);
            });
        });
    }
    group.finish();
}

fn batch_benches(c: &mut Criterion) {
    let limits = bench_limits();

    let gs_gf16_params = GsParams::search(64, 16, 24, limits).expect("gf16 gs params");
    let gs_gf16_dom = EvaluationDomain::<Gf16>::additive_subspace(64).expect("gf16 subspace");
    let gs_gf16 = gs::Decoder::new_binary(gs_gf16_dom, gs_gf16_params, limits)
        .expect("gs gf16 decoder")
        .with_selection(Selection::WithinRadius)
        .with_candidate_order(CandidateOrder::Distance);

    let gs_gf8_params = GsParams::search(63, 31, 17, limits).expect("gf8 gs params");
    let gs_gf8_dom =
        EvaluationDomain::<Gf8B>::arbitrary(arbitrary_points::<Gf8B>(63, 1)).expect("gf8 domain");
    let gs_gf8 = gs::Decoder::new_binary(gs_gf8_dom, gs_gf8_params, limits)
        .expect("gs gf8 decoder")
        .with_selection(Selection::WithinRadius)
        .with_candidate_order(CandidateOrder::Distance);

    let kv_gf8_dom =
        EvaluationDomain::<Gf8B>::arbitrary(arbitrary_points::<Gf8B>(63, 1)).expect("kv domain");
    let kv_gf8_cfg = Config::new(31, Budget::Cost(250), Assignment::Greedy);
    let kv_gf8 = kv::Decoder::new_binary(kv_gf8_dom, kv_gf8_cfg, limits).expect("kv gf8 decoder");

    for &batch_size in &[16usize, 64] {
        bench_gs_batch(c, "gf16_rs64_16", &gs_gf16, 16, 24, batch_size, 0xBA7C_0001);
        bench_gs_batch(c, "gf8_rs63_31", &gs_gf8, 31, 17, batch_size, 0xBA7C_0002);
        bench_kv_batch(c, "gf8_rs63_31", &kv_gf8, 31, 12, batch_size, 0xBA7C_0003);
    }
}

criterion_group!(benches, batch_benches);
criterion_main!(benches);
