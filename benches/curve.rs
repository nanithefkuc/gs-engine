//! Algebraic-geometry curve list-decoding (`curve::GsDecoder`, `curve::KvDecoder`,
//! and `curve::Interpolator`) benchmarks.

#![forbid(unsafe_code)]

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{self, BinaryField};
use fgf::extension::{Components, Extension, ExtensionSpec, Relation};
use fgf::prime::Residue;
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField};
use funcfield::curves;
use funcfield::divisor::Divisor;
use funcfield::params::Limits as FuncFieldLimits;
use funcfield::space::EvaluationWorkspace;
use gs_engine::curve::{Bounds, Geometry, GsDecoder, HardParams, Interpolator, KvDecoder};
use gs_engine::gs::{CandidateOrder, Selection};
use gs_engine::interpolation::{MatrixView, Multiplicity};
use gs_engine::kv::{Assignment, Budget, Config};
use gs_engine::params::Limits;
use softmetric::qary::QarySlab;

type Gf4 = FiniteField<2, 2, binary::Polynomial<0b111>>;
type Gf8 = FiniteField<2, 3, binary::Polynomial<0b1011>>;
type Fp3 = FiniteField<3, 1, Residue>;

struct Gf9Spec;
impl ExtensionSpec<2> for Gf9Spec {
    type Base = Fp3;
    type Storage = Components;
    const NAME: &'static str = "GF(9)";
    const RELATION: Relation = Relation::from_coordinates(&[1, 0]);
}
type Gf9 = FiniteField<3, 2, Extension<Gf9Spec, 2>>;

fn bench_limits() -> Limits {
    Limits::new(16, 32, 16_384, usize::MAX, usize::MAX, 1_000_000, 64)
}

fn ff_limits() -> FuncFieldLimits {
    FuncFieldLimits::new()
}

fn deterministic_coords<F: FieldBuffer>(k: usize, mut seed: u64) -> Vec<Elem<F>> {
    let mut out = Vec::with_capacity(k);
    for _ in 0..k {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let idx = (seed as u128) % F::ORDER;
        out.push(Elem::<F>::from_index(idx).expect("index < field order"));
    }
    out
}

fn encode_and_corrupt<F: FieldBuffer>(
    geometry: &Geometry<F>,
    coords: &[Elem<F>],
    errors: usize,
) -> (Vec<Elem<F>>, Vec<Elem<F>>) {
    let n = geometry.code_length();
    let mut cw = vec![Elem::<F>::ZERO; n];
    let mut ws = EvaluationWorkspace::<F>::new();
    geometry
        .evaluation_plan()
        .evaluate_slice_into(coords, &mut ws, &mut cw)
        .expect("encode");
    let mut rx = cw.clone();
    if let Some(quot) = n.checked_div(errors) {
        let step = quot.max(1);
        for i in 0..errors {
            let pos = (i * step + i / n) % n;
            rx[pos] = rx[pos].add(Elem::<F>::ONE);
        }
    }
    (cw, rx)
}

fn build_hermitian_geometry<F: FieldBuffer>(pole_mult: i64) -> Geometry<F> {
    let curve = curves::hermitian::<F>(ff_limits()).expect("hermitian curve");
    let field = curve.into_field();
    let p_inf = field.infinite_places()[0].clone();
    let places: Vec<_> = field
        .rational_places(ff_limits())
        .expect("rational places")
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let g = Divisor::from_place(p_inf, pole_mult);
    let space = field.riemann_roch_space(&g, ff_limits()).expect("RR space");
    Geometry::new(space, places, ff_limits()).expect("valid AG geometry")
}

fn bench_curve_gs_binary<F: FieldBuffer + BinaryField>(
    c: &mut Criterion,
    group_name: &str,
    case_name: &str,
    geometry: Geometry<F>,
    radius: usize,
    seed: u64,
) {
    let limits = bench_limits();
    let params = HardParams::search(&geometry, radius, limits).expect("feasible params");
    let decoder = GsDecoder::new_binary(geometry, params, limits, ff_limits())
        .expect("curve binary GS decoder")
        .with_selection(Selection::WithinRadius)
        .with_candidate_order(CandidateOrder::Distance);
    let coords = deterministic_coords::<F>(decoder.geometry().dimension(), seed);
    let (_, received) = encode_and_corrupt(decoder.geometry(), &coords, radius);
    let mut ws = decoder.workspace().expect("workspace");
    let mut out = decoder.candidate_list().expect("candidate list");

    let report = decoder
        .decode_into(&received, &mut ws, &mut out)
        .expect("warmup decode");
    assert!(
        report.candidates() >= 1
            && out
                .iter()
                .any(|cand| cand.coordinates() == coords.as_slice()),
        "{group_name}/{case_name}: warmup failed to recover planted codeword"
    );

    let mut group = c.benchmark_group(format!("curve/{group_name}"));
    group.bench_function(case_name, |b| {
        b.iter(|| {
            let res = decoder
                .decode_into(black_box(&received), &mut ws, &mut out)
                .expect("decode");
            black_box(res);
        });
    });
    group.finish();
}

fn bench_curve_gs_generic<F: FieldBuffer>(
    c: &mut Criterion,
    group_name: &str,
    case_name: &str,
    geometry: Geometry<F>,
    radius: usize,
    seed: u64,
) {
    let limits = bench_limits();
    let params = HardParams::search(&geometry, radius, limits).expect("feasible params");
    let decoder = GsDecoder::new(geometry, params, limits, ff_limits())
        .expect("curve generic GS decoder")
        .with_selection(Selection::WithinRadius)
        .with_candidate_order(CandidateOrder::Distance);
    let coords = deterministic_coords::<F>(decoder.geometry().dimension(), seed);
    let (_, received) = encode_and_corrupt(decoder.geometry(), &coords, radius);
    let mut ws = decoder.workspace().expect("workspace");
    let mut out = decoder.candidate_list().expect("candidate list");

    let report = decoder
        .decode_into(&received, &mut ws, &mut out)
        .expect("warmup decode");
    assert!(
        report.candidates() >= 1
            && out
                .iter()
                .any(|cand| cand.coordinates() == coords.as_slice()),
        "{group_name}/{case_name}: warmup failed to recover planted codeword"
    );

    let mut group = c.benchmark_group(format!("curve/{group_name}"));
    group.bench_function(case_name, |b| {
        b.iter(|| {
            let res = decoder
                .decode_into(black_box(&received), &mut ws, &mut out)
                .expect("decode");
            black_box(res);
        });
    });
    group.finish();
}

fn bench_hermitian_kv_and_interp(c: &mut Criterion) {
    let limits = bench_limits();
    let geom = build_hermitian_geometry::<Gf9>(8);
    let n = geom.code_length();
    let k = geom.dimension();
    let coords = deterministic_coords::<Gf9>(k, 0xC0DE_0003);
    let (cw, _) = encode_and_corrupt(&geom, &coords, 0);

    let q = usize::try_from(Gf9::ORDER).expect("order fits usize");
    let mut ll = vec![-6.0_f32; n * q];
    for (i, &sym) in cw.iter().enumerate() {
        let s = usize::try_from(sym.to_index()).expect("index fits usize");
        if i < 6 {
            ll[i * q + ((s + 1) % q)] = 0.0;
            ll[i * q + s] = -0.25;
        } else {
            ll[i * q + s] = 0.0;
        }
    }
    let slab = QarySlab::<Gf9>::from_log_likelihoods(&ll).expect("qary slab");
    let cfg = Config::new(k, Budget::Cost(45), Assignment::Greedy);
    let kv_dec = KvDecoder::new(geom.clone(), cfg, limits, ff_limits()).expect("kv decoder");
    let mut kv_ws = kv_dec.workspace().expect("kv workspace");
    let mut kv_out = kv_dec.candidate_list().expect("kv candidates");
    let rep = kv_dec
        .decode_into(slab.as_view(), &mut kv_ws, &mut kv_out)
        .expect("kv warmup");
    assert!(rep.candidates() >= 1 && kv_out.get(0).unwrap().coordinates() == coords.as_slice());

    let mut group = c.benchmark_group("curve/hermitian_f9");
    group.bench_function("kv_n27_deg8_cost45", |b| {
        b.iter(|| {
            let res = kv_dec
                .decode_into(black_box(slab.as_view()), &mut kv_ws, &mut kv_out)
                .expect("kv decode");
            black_box(res);
        });
    });

    let offsets: Vec<usize> = (0..=n).collect();
    let entries: Vec<Multiplicity<Gf9>> = cw
        .iter()
        .map(|&symbol| Multiplicity {
            symbol,
            multiplicity: 1,
        })
        .collect();
    let mat = MatrixView::new(&offsets, &entries).expect("matrix view");
    let bounds =
        Bounds::for_cost(geom.genus(), geom.divisor_degree(), mat.cost(), 8).expect("bounds");
    let interp = Interpolator::new(geom, bounds, 1, limits, ff_limits()).expect("interpolator");
    let mut i_ws = interp.workspace().expect("interp workspace");
    let mut q_out = interp.interpolant().expect("interpolant");
    interp
        .interpolate_into(mat, bounds, &mut i_ws, &mut q_out)
        .expect("interp warmup");
    group.bench_function("interp_n27_deg8_m1", |b| {
        b.iter(|| {
            let res = interp
                .interpolate_into(black_box(mat), bounds, &mut i_ws, &mut q_out)
                .expect("interp");
            black_box(res);
        });
    });
    group.finish();
}

fn curve_benches(c: &mut Criterion) {
    let h4 = build_hermitian_geometry::<Gf4>(3);
    bench_curve_gs_binary(c, "hermitian_f4", "gs_n8_deg3_tau2", h4, 2, 0xC0DE_0001);

    let h9 = build_hermitian_geometry::<Gf9>(8);
    bench_curve_gs_generic(c, "hermitian_f9", "gs_n27_deg8_tau11", h9, 11, 0xC0DE_0002);

    let klein = curves::klein_quartic::<Gf8>(ff_limits()).expect("klein quartic");
    let k_field = klein.into_field();
    let k_inf = k_field.infinite_places()[0].clone();
    let k_places: Vec<_> = k_field
        .rational_places(ff_limits())
        .expect("klein places")
        .into_iter()
        .filter(|p| p.key() != k_inf.key())
        .collect();
    let k_space = k_field
        .riemann_roch_space(&Divisor::from_place(k_inf, 6), ff_limits())
        .expect("klein RR");
    let k_geom = Geometry::new(k_space, k_places, ff_limits()).expect("klein geometry");
    bench_curve_gs_binary(c, "klein_f8", "gs_deg6_tau8", k_geom, 8, 0xC0DE_0004);

    bench_hermitian_kv_and_interp(c);
}

criterion_group!(benches, curve_benches);
criterion_main!(benches);
