//! Public hard-decision Guruswami–Sudan (`gs::Decoder::decode_into`) benchmarks.

#![forbid(unsafe_code)]

use std::hint::black_box;

use butterfly_fft::ntt::NttPlan;
use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{self, BinaryField};
use fgf::extension::Extension;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::gs::{CandidateOrder, Decoder, Selection};
use gs_engine::params::{GsParams, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;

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

fn corrupt_codeword<F: FieldBuffer>(
    points: &[Elem<F>],
    msg: &Polynomial<F>,
    errors: usize,
) -> Vec<Elem<F>> {
    let n = points.len();
    let mut received: Vec<Elem<F>> = points.iter().map(|&x| msg.evaluate(x)).collect();
    if let Some(quot) = n.checked_div(errors) {
        let step = quot.max(1);
        for i in 0..errors {
            let pos = (i * step + i / n) % n;
            received[pos] = received[pos].add(Elem::<F>::ONE);
        }
    }
    received
}

fn arbitrary_points<F: FieldBuffer>(n: usize, start: u128) -> Vec<Elem<F>> {
    (0..n)
        .map(|i| Elem::<F>::from_index(start + i as u128).expect("point fits field order"))
        .collect()
}

fn bench_decoder_case<F: FieldBuffer>(
    c: &mut Criterion,
    group_name: &str,
    case_name: &str,
    decoder: Decoder<F>,
    dimension: usize,
    errors: usize,
    seed: u64,
) {
    let decoder = decoder
        .with_selection(Selection::WithinRadius)
        .with_candidate_order(CandidateOrder::Distance);
    let msg = deterministic_message::<F>(dimension, seed);
    let received = corrupt_codeword(decoder.points(), &msg, errors);

    let mut ws = decoder.workspace().expect("workspace");
    let mut output = decoder.candidate_list().expect("candidate list");

    let report = decoder
        .decode_into(&received, &mut ws, &mut output)
        .expect("warmup decode");
    assert!(
        report.candidates() >= 1 && output.iter().any(|cand| cand.polynomial() == &msg),
        "{group_name}/{case_name}: warmup failed to recover planted message"
    );

    eprintln!(
        "gs/{group_name}/{case_name}: backend={:?} s={} l={} D={}",
        fgf::backend_for::<F>(),
        decoder.params().multiplicity(),
        decoder.params().y_degree(),
        decoder.params().weighted_degree(),
    );

    let mut group = c.benchmark_group(format!("gs/{group_name}"));
    group.bench_function(case_name, |b| {
        b.iter(|| {
            let res = decoder
                .decode_into(black_box(&received), &mut ws, &mut output)
                .expect("decode");
            black_box(res);
        });
    });
    group.finish();
}

fn bench_binary_arbitrary<F: FieldBuffer + BinaryField>(
    c: &mut Criterion,
    field_label: &str,
    n: usize,
    k: usize,
    radius: usize,
    seed: u64,
) {
    let limits = bench_limits();
    let params = GsParams::search(n, k, radius, limits).expect("feasible GS params");
    let domain = EvaluationDomain::<F>::arbitrary(arbitrary_points::<F>(n, 1)).expect("domain");
    let decoder = Decoder::new_binary(domain, params, limits).expect("binary GS decoder");
    bench_decoder_case(
        c,
        field_label,
        &format!("rs_{n}_{k}_tau{radius}"),
        decoder,
        k,
        radius,
        seed,
    );
}

fn bench_goldilocks_ntt(c: &mut Criterion, n: usize, k: usize, radius: usize, seed: u64) {
    let limits = bench_limits();
    let params = GsParams::search(n, k, radius, limits).expect("feasible GS params");
    let plan = NttPlan::<Goldilocks>::new(n);
    let shift = Elem::<Goldilocks>::from_raw(7);
    let decoder = Decoder::new_ntt(plan, shift, params, limits).expect("ntt GS decoder");
    bench_decoder_case(
        c,
        "goldilocks_ntt",
        &format!("rs_{n}_{k}_tau{radius}"),
        decoder,
        k,
        radius,
        seed,
    );
}

fn bench_mersenne31(c: &mut Criterion, n: usize, k: usize, radius: usize, seed: u64) {
    let limits = bench_limits();
    let params = GsParams::search(n, k, radius, limits).expect("feasible GS params");
    let domain =
        EvaluationDomain::<Mersenne31>::arbitrary(arbitrary_points::<Mersenne31>(n, 0)).unwrap();
    let decoder = Decoder::new(domain, params, limits).expect("m31 GS decoder");
    bench_decoder_case(
        c,
        "mersenne31",
        &format!("rs_{n}_{k}_tau{radius}"),
        decoder,
        k,
        radius,
        seed,
    );
}

fn gs_benches(c: &mut Criterion) {
    bench_binary_arbitrary::<Gf16>(c, "gf16", 15, 5, 6, 0xA11C_E001);
    bench_binary_arbitrary::<Gf8B>(c, "gf8", 63, 31, 17, 0xA11C_E002);
    bench_binary_arbitrary::<Gf8B>(c, "gf8", 255, 223, 16, 0xA11C_E003);
    bench_goldilocks_ntt(c, 64, 32, 17, 0xA11C_E004);
    bench_goldilocks_ntt(c, 128, 96, 16, 0xA11C_E005);
    bench_mersenne31(c, 32, 16, 9, 0xA11C_E006);
}

criterion_group!(benches, gs_benches);
criterion_main!(benches);
