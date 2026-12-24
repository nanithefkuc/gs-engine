//! Criterion benchmarks for Folded RS dilation, Multiplicity differential,
//! and multiplicity-weighted Hermite GS decoding (`required-features = ["linear"]`).

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::gs::{DifferentialDecoder, DilationDecoder, HermiteDecoder};
use gs_engine::list::AffineSubspace;
use gs_engine::params::{HermiteParams, Limits, LinearLimits, LinearParams};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;

type Gf256 = FiniteField<2, 8, BinaryPoly<{ AES }>>;
type Gf257 = FiniteField<257, 1>;

fn encode_folded<F: FieldBuffer>(
    anchors: &[Elem<F>],
    gamma: Elem<F>,
    folding: usize,
    msg: &Polynomial<F>,
) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(anchors.len() * folding);
    for &alpha in anchors {
        let mut p = alpha;
        for _ in 0..folding {
            out.push(msg.evaluate(p));
            p = p.mul(gamma);
        }
    }
    out
}

fn encode_jets<F: FieldBuffer>(anchors: &[Elem<F>], m: usize, msg: &Polynomial<F>) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(anchors.len() * m);
    for &alpha in anchors {
        for u in 0..m {
            out.push(msg.evaluate_hasse(alpha, u));
        }
    }
    out
}

fn bench_dilation(c: &mut Criterion) {
    let limits = LinearLimits::new(8, 4_096, usize::MAX);
    // Primitive element 3 in GF(257) has order 256; 16 blocks of folding 4 = 64 distinct points.
    let gamma = Elem::<Gf257>::from_raw(3);
    let mut cur = Elem::<Gf257>::ONE;
    let mut anchors = Vec::with_capacity(16);
    let step = gamma.mul(gamma).mul(gamma).mul(gamma);
    for _ in 0..16 {
        anchors.push(cur);
        cur = cur.mul(step);
    }
    let params = LinearParams::folded_rs(16, 4, 6, 3, 9, limits).expect("frs params");
    let dec = DilationDecoder::new(anchors.clone(), gamma, params, limits).expect("dilation dec");
    let msg = Polynomial::from_coefficients(&[
        Elem::<Gf257>::from_raw(5),
        Elem::<Gf257>::from_raw(17),
        Elem::<Gf257>::from_raw(41),
        Elem::<Gf257>::from_raw(89),
        Elem::<Gf257>::from_raw(123),
        Elem::<Gf257>::from_raw(7),
    ])
    .expect("msg");
    let mut rx = encode_folded(&anchors, gamma, 4, &msg);
    for b in 0..9usize {
        rx[b * 4] = rx[b * 4].add(Elem::<Gf257>::ONE);
    }
    let mut ws = dec.workspace().expect("ws");
    let mut sub = AffineSubspace::empty();
    let mut out = dec.candidate_list().expect("list");
    dec.decode_into(&rx, &mut ws, &mut sub, &mut out)
        .expect("warmup");
    assert!(out.iter().any(|cand| cand.polynomial() == &msg));

    let mut group = c.benchmark_group("linear/dilation_gf257");
    group.bench_function("frs_n16_m4_k6_s3_tau9", |b| {
        b.iter(|| {
            let rep = dec
                .decode_into(black_box(&rx), &mut ws, &mut sub, &mut out)
                .expect("decode");
            black_box(rep);
        });
    });
    group.finish();
}

fn bench_differential(c: &mut Criterion) {
    let limits = LinearLimits::new(8, 4_096, usize::MAX);
    let anchors: Vec<_> = (0_u64..16).map(Elem::<Gf257>::from_raw).collect();
    let params = LinearParams::multiplicity(16, 4, 6, 3, 10, limits).expect("mult params");
    let dec = DifferentialDecoder::new_certified(anchors.clone(), params, limits)
        .expect("differential dec");
    let msg = Polynomial::from_coefficients(&[
        Elem::<Gf257>::from_raw(3),
        Elem::<Gf257>::from_raw(11),
        Elem::<Gf257>::from_raw(29),
        Elem::<Gf257>::from_raw(61),
        Elem::<Gf257>::from_raw(97),
        Elem::<Gf257>::from_raw(2),
    ])
    .expect("msg");
    let mut rx = encode_jets(&anchors, 4, &msg);
    for b in 0..10usize {
        rx[b * 4] = rx[b * 4].add(Elem::<Gf257>::ONE);
    }
    let mut ws = dec.workspace().expect("ws");
    let mut sub = AffineSubspace::empty();
    let mut out = dec.candidate_list().expect("list");
    dec.decode_into(&rx, &mut ws, &mut sub, &mut out)
        .expect("warmup");
    assert!(out.iter().any(|cand| cand.polynomial() == &msg));

    let mut group = c.benchmark_group("linear/differential_gf257");
    group.bench_function("mult_n16_m4_k6_s3_tau10", |b| {
        b.iter(|| {
            let rep = dec
                .decode_into(black_box(&rx), &mut ws, &mut sub, &mut out)
                .expect("decode");
            black_box(rep);
        });
    });
    group.finish();
}

fn bench_hermite(c: &mut Criterion) {
    let limits = Limits::new(16, 32, 32_768, usize::MAX, usize::MAX, 1_000_000, 64);
    let points: Vec<_> = (0_u128..16)
        .map(|i| Elem::<Gf256>::from_index(i).expect("elem"))
        .collect();
    let domain = EvaluationDomain::arbitrary(points).expect("domain");
    let params = HermiteParams::search(16, 2, 6, 9, limits).expect("hermite params");
    let dec = HermiteDecoder::new_binary(&domain, params, limits).expect("hermite dec");
    let msg = Polynomial::from_coefficients(&[
        Elem::<Gf256>::from_raw(3),
        Elem::<Gf256>::from_raw(17),
        Elem::<Gf256>::from_raw(0x42),
        Elem::<Gf256>::from_raw(9),
        Elem::<Gf256>::from_raw(0xA5),
        Elem::<Gf256>::from_raw(1),
    ])
    .expect("msg");
    let mut rx = encode_jets(dec.points(), 2, &msg);
    for b in 0..9usize {
        rx[b * 2] = rx[b * 2].add(Elem::<Gf256>::ONE);
    }
    let mut ws = dec.workspace().expect("ws");
    let mut out = dec.candidate_list().expect("list");
    dec.decode_into(&rx, &mut ws, &mut out).expect("warmup");
    assert!(out.iter().any(|cand| cand.polynomial() == &msg));

    let mut group = c.benchmark_group("linear/hermite_gf256");
    group.bench_function("hermite_n16_m2_k6_tau9", |b| {
        b.iter(|| {
            let rep = dec
                .decode_into(black_box(&rx), &mut ws, &mut out)
                .expect("decode");
            black_box(rep);
        });
    });
    group.finish();
}

criterion_group!(benches, bench_dilation, bench_differential, bench_hermite);
criterion_main!(benches);
