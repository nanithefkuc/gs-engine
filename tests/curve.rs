//! Comprehensive algebraic-geometry curve list-decoding, interpolation,
//! adversarial falsifier, and error/panic contract tests (`curve` feature).

#![cfg(feature = "curve")]

use fgf::binary::Polynomial as BinaryPoly;
use fgf::extension::{Components, Extension, ExtensionSpec, Relation};
use fgf::prime::{Mersenne31, Residue};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField};
use funcfield::curves;
use funcfield::divisor::Divisor;
use funcfield::params::Limits as FfLimits;
use funcfield::place::{ExpansionWorkspace, RationalPlace};
use funcfield::space::EvaluationWorkspace;
use gs_engine::curve::{
    Bounds, CandidateList, DecodeReport, Geometry, GsDecoder, HardParams, Interpolant,
    Interpolator, KvDecoder, Workspace,
};
use gs_engine::error::Error;
use gs_engine::gs::{self, CandidateOrder, Selection};
use gs_engine::interpolation::{MatrixView, Multiplicity, MultiplicityMatrix};
use gs_engine::kv::{
    self, Assignment, Budget, Config, Omitted, SparseSymbol, SparseView, UniformRowPolicy,
};
use gs_engine::list::Metrics;
use gs_engine::params::{GsParams, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::{Polynomial, binomial};
use softmetric::channel::awgn_llr_into;
use softmetric::qary::QarySlab;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{FrameAddress, Seed};

type Gf4 = FiniteField<2, 2, BinaryPoly<0b111>>;
type Gf8 = FiniteField<2, 3, BinaryPoly<0b1011>>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0b10011>>;
type Fp3 = FiniteField<3, 1, Residue>;
type Fp5 = FiniteField<5, 1, Residue>;
type Fp7 = FiniteField<7, 1, Residue>;

struct Gf9Spec;
impl ExtensionSpec<2> for Gf9Spec {
    type Base = Fp3;
    type Storage = Components;
    const NAME: &'static str = "GF(9)";
    const RELATION: Relation = Relation::from_coordinates(&[1, 0]); // t^2 + 1
}
type Gf9 = FiniteField<3, 2, Extension<Gf9Spec, 2>>;

fn generous_limits() -> Limits {
    Limits::new(16, 32, 16_384, 32_000_000, 64_000_000, 500_000, 64)
}

fn ff_limits() -> FfLimits {
    FfLimits::new()
}

fn encode<F: FieldBuffer>(geometry: &Geometry<F>, coords: &[Elem<F>]) -> Vec<Elem<F>> {
    let mut cw = vec![Elem::<F>::ZERO; geometry.code_length()];
    let mut ws = EvaluationWorkspace::<F>::new();
    geometry
        .evaluation_plan()
        .evaluate_slice_into(coords, &mut ws, &mut cw)
        .expect("encode");
    cw
}

fn corrupt<F: FieldBuffer>(cw: &[Elem<F>], positions: &[usize], step: u128) -> Vec<Elem<F>> {
    let mut rx = cw.to_vec();
    for (idx, &pos) in positions.iter().enumerate() {
        let delta_idx = 1 + ((step + idx as u128) % (F::ORDER - 1));
        let delta = Elem::<F>::from_index(delta_idx).unwrap();
        rx[pos] = rx[pos].add(delta);
    }
    rx
}

fn hamming_distance<F: FieldBuffer>(a: &[Elem<F>], b: &[Elem<F>]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// Independent global Hasse verifier reconstructing each `q_j` as a global
/// `funcfield::function::Function` and expanding via `Function::expand_window_into`.
fn verify_global_hasse<F: FieldBuffer>(
    geometry: &Geometry<F>,
    interpolant: &Interpolant<F>,
    matrix: MatrixView<'_, F>,
) -> bool {
    if interpolant.is_zero() {
        return false;
    }
    let y_deg = interpolant.y_degree().unwrap();
    let target_b = interpolant.target_divisor().unwrap().unwrap();
    let mut q_funcs = Vec::with_capacity(y_deg + 1);
    for j in 0..=y_deg {
        q_funcs.push(interpolant.y_coefficient(j).unwrap().unwrap());
    }
    let mut exp_ws = ExpansionWorkspace::<F>::new();
    let field = geometry.field();

    for (place_idx, place) in geometry.places().iter().enumerate() {
        let row = matrix.row(place_idx).unwrap();
        if row.is_empty() {
            continue;
        }
        let param = field.canonical_parameter(place).unwrap();
        let b_i = target_b.coefficient(place.as_place());
        let max_m = row.iter().map(|e| e.multiplicity).max().unwrap();
        let start = -b_i;
        let raw_cutoff = start + i64::try_from(max_m).unwrap();
        let eff_cutoff = raw_cutoff.max(1);
        let eff_span = usize::try_from(eff_cutoff - start).unwrap();
        let mut jets = vec![vec![Elem::<F>::ZERO; eff_span]; y_deg + 1];
        for j in 0..=y_deg {
            q_funcs[j]
                .expand_window_into(&param, start, eff_cutoff, &mut exp_ws, &mut jets[j])
                .unwrap();
        }
        for entry in row {
            let m = entry.multiplicity;
            let mut pows = vec![Elem::<F>::ONE; y_deg + 1];
            for d in 1..=y_deg {
                pows[d] = pows[d - 1].mul(entry.symbol);
            }
            for u in 0..m {
                for v in 0..(m - u) {
                    let mut acc = Elem::<F>::ZERO;
                    for (j, jet_j) in jets.iter().enumerate().take(y_deg + 1).skip(v) {
                        let c = binomial::<F>(j, v);
                        if !c.is_zero() {
                            acc = acc.add(c.mul(pows[j - v]).mul(jet_j[u]));
                        }
                    }
                    if !acc.is_zero() {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Enumerate every codeword in `C_L(D, G)` within Hamming `radius` of `received`
/// for small full-codebook oracle checks.
fn brute_force_ball<F: FieldBuffer>(
    geometry: &Geometry<F>,
    received: &[Elem<F>],
    radius: usize,
) -> Vec<Vec<Elem<F>>> {
    let k = geometry.dimension();
    let q = usize::try_from(F::ORDER).unwrap();
    let total = q.checked_pow(u32::try_from(k).unwrap()).unwrap();
    let mut coords = vec![Elem::<F>::ZERO; k];
    let mut cw = vec![Elem::<F>::ZERO; geometry.code_length()];
    let mut ws = EvaluationWorkspace::<F>::new();
    let mut hits = Vec::new();
    for code_idx in 0..total {
        let mut tmp = code_idx;
        for c in &mut coords {
            *c = Elem::<F>::from_index((tmp % q) as u128).unwrap();
            tmp /= q;
        }
        geometry
            .evaluation_plan()
            .evaluate_slice_into(&coords, &mut ws, &mut cw)
            .unwrap();
        if hamming_distance(&cw, received) <= radius {
            hits.push(coords.clone());
        }
    }
    hits.sort_by(|a, b| {
        for (x, y) in a.iter().zip(b.iter()) {
            let o = x.to_index().cmp(&y.to_index());
            if o != core::cmp::Ordering::Equal {
                return o;
            }
        }
        core::cmp::Ordering::Equal
    });
    hits
}

fn poly_u64<F: FieldBuffer>(coeffs: &[u64]) -> Polynomial<F> {
    let elems: Vec<_> = coeffs
        .iter()
        .map(|&v| Elem::<F>::from_residue(v).unwrap())
        .collect();
    Polynomial::from_coefficients(&elems).unwrap()
}

// ============================================================================
// 1. Genus-0 RationalField isomorphism vs genus-0 gs::Decoder and kv::Decoder
// ============================================================================

#[test]
fn genus0_rational_field_isomorphic_to_rs_gs_and_kv_binary_and_prime() {
    let limits = generous_limits();

    // (a) Binary GF(16), n = 15, k = 5, radius = 6 (beyond half distance d=11).
    let p1 = curves::projective_line::<Gf16>().unwrap().into_field();
    let p_inf = p1.infinite_places()[0].clone();
    let mut finite_places: Vec<RationalPlace<Gf16>> = p1
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .take(15)
        .collect();
    // Sort places by x-coordinate index for clean comparison.
    finite_places.sort_by_key(|p| p.x_coordinate().unwrap().to_index());
    let points: Vec<Elem<Gf16>> = finite_places
        .iter()
        .map(|p| p.x_coordinate().unwrap())
        .collect();

    let g = Divisor::from_place(p_inf, 4); // k = 5, deg(G) = 4
    let space = p1.riemann_roch_space(&g, ff_limits()).unwrap();
    let geom = Geometry::new(space, finite_places, ff_limits()).unwrap();

    let c_params = HardParams::search(&geom, 6, limits).unwrap();
    let rs_params = GsParams::search(15, 5, 6, limits).unwrap();
    assert_eq!(c_params.multiplicity(), rs_params.multiplicity());
    assert_eq!(c_params.y_degree(), rs_params.y_degree());
    assert_eq!(c_params.degree_bound(), rs_params.weighted_degree());

    let c_dec = GsDecoder::new_binary(geom.clone(), c_params, limits, ff_limits())
        .unwrap()
        .with_selection(Selection::WithinRadius)
        .with_candidate_order(CandidateOrder::Distance);
    let rs_dec = gs::Decoder::new_binary(
        EvaluationDomain::arbitrary(points.clone()).unwrap(),
        rs_params,
        limits,
    )
    .unwrap()
    .with_selection(Selection::WithinRadius)
    .with_candidate_order(CandidateOrder::Distance);

    let msg_coords: Vec<Elem<Gf16>> = [3u128, 7, 1, 12, 9]
        .into_iter()
        .map(|i| Elem::<Gf16>::from_index(i).unwrap())
        .collect();
    let cw = encode(&geom, &msg_coords);
    let rx = corrupt(&cw, &[0, 2, 5, 8, 11, 14], 2);

    let mut c_ws = c_dec.workspace().unwrap();
    let mut c_out = c_dec.candidate_list().unwrap();
    let c_rep = c_dec.decode_into(&rx, &mut c_ws, &mut c_out).unwrap();

    let mut rs_ws = rs_dec.workspace().unwrap();
    let mut rs_out = rs_dec.candidate_list().unwrap();
    let rs_rep = rs_dec.decode_into(&rx, &mut rs_ws, &mut rs_out).unwrap();

    assert_eq!(c_rep.candidates(), rs_rep.candidates());
    assert!(c_rep.candidates() >= 1);
    for (cc, rc) in c_out.iter().zip(rs_out.iter()) {
        assert_eq!(cc.metrics(), rc.metrics());
        let expected_cw: Vec<_> = points
            .iter()
            .map(|&x| rc.polynomial().evaluate(x))
            .collect();
        assert_eq!(cc.codeword(), expected_cw.as_slice());
        // Verify to_coordinates round-trip.
        let tagged = cc.to_coordinates(geom.space());
        assert_eq!(tagged.as_slice(), cc.coordinates());
    }

    // Also verify KV isomorphism on same GF(16) geometry (dense + sparse).
    let q = usize::try_from(Gf16::ORDER).unwrap();
    let mut ll = vec![-6.0_f32; 15 * q];
    let mut sp_off = vec![0usize];
    let mut sp_ent = Vec::new();
    let sp_om = vec![Omitted::Background(-6.0); 15];
    for (i, &sym) in cw.iter().enumerate() {
        let s = usize::try_from(sym.to_index()).unwrap();
        let alt = (s + 3) % q;
        if i < 6 {
            ll[i * q + alt] = 0.0;
            ll[i * q + s] = -0.25;
            let mut row = vec![
                SparseSymbol {
                    symbol: sym,
                    log_likelihood: -0.25,
                },
                SparseSymbol {
                    symbol: Elem::<Gf16>::from_index(alt as u128).unwrap(),
                    log_likelihood: 0.0,
                },
            ];
            row.sort_by_key(|e| e.symbol.to_index());
            sp_ent.extend_from_slice(&row);
        } else {
            ll[i * q + s] = 0.0;
            sp_ent.push(SparseSymbol {
                symbol: sym,
                log_likelihood: 0.0,
            });
        }
        sp_off.push(sp_ent.len());
    }
    let slab = QarySlab::<Gf16>::from_log_likelihoods(&ll).unwrap();
    let sparse = SparseView::new(&sp_off, &sp_ent, &sp_om).unwrap();

    let kv_cfg = Config::new(5, Budget::Cost(48), Assignment::Greedy);
    let c_kv = KvDecoder::new_binary(geom, kv_cfg, limits, ff_limits()).unwrap();
    let rs_kv = kv::Decoder::new_binary(
        EvaluationDomain::arbitrary(points.clone()).unwrap(),
        kv_cfg,
        limits,
    )
    .unwrap();

    let mut c_kvs = c_kv.workspace().unwrap();
    let mut c_kout = c_kv.candidate_list().unwrap();
    let mut rs_kvs = rs_kv.workspace().unwrap();
    let mut rs_kout = rs_kv.candidate_list().unwrap();

    let ck_rep = c_kv
        .decode_into(slab.as_view(), &mut c_kvs, &mut c_kout)
        .unwrap();
    let rsk_rep = rs_kv
        .decode_into(slab.as_view(), &mut rs_kvs, &mut rs_kout)
        .unwrap();
    assert_eq!(ck_rep.assignment(), Some(rsk_rep.assignment()));
    assert_eq!(c_kout.get(0).unwrap().codeword(), cw.as_slice());
    assert_eq!(
        c_kout.get(0).unwrap().metrics(),
        rs_kout.get(0).unwrap().metrics()
    );

    // Sparse KV matches dense KV.
    let mut c_kout_sp = c_kv.candidate_list().unwrap();
    let ck_sp_rep = c_kv
        .decode_sparse_into(sparse, &mut c_kvs, &mut c_kout_sp)
        .unwrap();
    assert_eq!(ck_sp_rep.assignment(), ck_rep.assignment());
    assert_eq!(c_kout_sp.get(0).unwrap().codeword(), cw.as_slice());

    // (b) Large odd-characteristic field Mersenne31 (|F| > 1024) with l >= 2
    // exercising `poly_ring::roots::base_field_roots`!
    let p1_m = curves::projective_line::<Mersenne31>()
        .unwrap()
        .into_field();
    let inf_m = p1_m.infinite_places()[0].clone();
    let mut places_m = Vec::new();
    for x in 1u32..=12 {
        let fibre = p1_m
            .places_above_x(Elem::<Mersenne31>::from_raw(x))
            .unwrap();
        places_m.push(fibre[0].clone().try_into_rational().unwrap());
    }
    let sp_m = p1_m
        .riemann_roch_space(&Divisor::from_place(inf_m, 2), ff_limits())
        .unwrap();
    let geom_m = Geometry::new(sp_m, places_m, ff_limits()).unwrap();
    let params_m = HardParams::search(&geom_m, 5, limits).unwrap();
    assert!(params_m.y_degree() >= 2);
    let dec_m = GsDecoder::new(geom_m.clone(), params_m, limits, ff_limits())
        .unwrap()
        .with_candidate_order(CandidateOrder::Distance);
    let coords_m = [
        Elem::<Mersenne31>::from_raw(11),
        Elem::<Mersenne31>::from_raw(23),
        Elem::<Mersenne31>::from_raw(7),
    ];
    let cw_m = encode(&geom_m, &coords_m);
    let rx_m = corrupt(&cw_m, &[0, 2, 4, 7, 10], 5);
    let mut ws_m = dec_m.workspace().unwrap();
    let mut out_m = dec_m.candidate_list().unwrap();
    let rep_m = dec_m.decode_into(&rx_m, &mut ws_m, &mut out_m).unwrap();
    assert!(rep_m.candidates() >= 1);
    assert!(out_m.iter().any(|c| c.coordinates() == coords_m.as_slice()));
}

// ============================================================================
// 2. Full-codebook brute-force oracles across curve families & presentations
// ============================================================================

#[test]
fn hermitian_f4_and_f9_onepoint_and_multipoint_brute_force_and_kv() {
    let limits = generous_limits();

    // Hermitian over GF(4): n = 8, g = 1, G = 3 P_inf (k = 3, |C| = 64 codewords!).
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places4: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    assert_eq!(places4.len(), 8);

    let g4 = Divisor::from_place(p_inf.clone(), 3);
    let sp4 = h4.riemann_roch_space(&g4, ff_limits()).unwrap();
    let geom4 = Geometry::new(sp4, places4.clone(), ff_limits()).unwrap();
    let params4 = HardParams::search(&geom4, 2, limits).unwrap();
    let dec4 = GsDecoder::new_binary(geom4.clone(), params4, limits, ff_limits())
        .unwrap()
        .with_selection(Selection::WithinRadius)
        .with_candidate_order(CandidateOrder::Canonical);

    let mut ws4 = dec4.workspace().unwrap();
    let mut out4 = dec4.candidate_list().unwrap();

    // Test multiple received words against full 64-codeword brute-force ball!
    for trial in 0u128..12 {
        let rx: Vec<Elem<Gf4>> = (0..8u128)
            .map(|i| Elem::<Gf4>::from_index((i * 3 + trial * 5 + (i * trial) % 4) % 4).unwrap())
            .collect();
        let expected = brute_force_ball(&geom4, &rx, params4.radius());
        let rep = dec4.decode_into(&rx, &mut ws4, &mut out4).unwrap();
        let got: Vec<Vec<Elem<Gf4>>> = out4.iter().map(|c| c.coordinates().to_vec()).collect();
        assert_eq!(got, expected, "Hermitian GF(4) trial {trial} mismatch");
        assert_eq!(rep.candidates(), expected.len());
    }

    // Multipoint G = P_inf + Q_1 + Q_2 (disjoint from D) on Hermitian GF(4):
    // Take 6 places in D and G = P_inf + places4[6] + places4[7] (deg 3, k = 3).
    let d_multi = places4[..6].to_vec();
    let g_multi = Divisor::from_place(p_inf, 1)
        .add(&Divisor::from_place(places4[6].clone().into_place(), 1))
        .unwrap()
        .add(&Divisor::from_place(places4[7].clone().into_place(), 1))
        .unwrap();
    let sp_m = h4.riemann_roch_space(&g_multi, ff_limits()).unwrap();
    let geom_m = Geometry::new(sp_m, d_multi, ff_limits()).unwrap();
    let params_m = HardParams::search(&geom_m, 1, limits).unwrap();
    let dec_m = GsDecoder::new_binary(geom_m.clone(), params_m, limits, ff_limits()).unwrap();
    let mut ws_m = dec_m.workspace().unwrap();
    let mut out_m = dec_m.candidate_list().unwrap();
    for trial in 0u128..8 {
        let rx: Vec<Elem<Gf4>> = (0..6u128)
            .map(|i| Elem::<Gf4>::from_index((i + trial * 3) % 4).unwrap())
            .collect();
        let expected = brute_force_ball(&geom_m, &rx, 1);
        dec_m.decode_into(&rx, &mut ws_m, &mut out_m).unwrap();
        let got: Vec<Vec<Elem<Gf4>>> = out_m.iter().map(|c| c.coordinates().to_vec()).collect();
        assert_eq!(got, expected, "Hermitian GF(4) multipoint trial {trial}");
    }

    // Hermitian over GF(9): n = 27, g = 3, G = 8 P_inf (k = 6, d* = 19, Johnson radius 11).
    let h9 = curves::hermitian::<Gf9>(ff_limits()).unwrap().into_field();
    let inf9 = h9.infinite_places()[0].clone();
    let places9: Vec<_> = h9
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != inf9.key())
        .collect();
    assert_eq!(places9.len(), 27);
    let sp9 = h9
        .riemann_roch_space(&Divisor::from_place(inf9, 8), ff_limits())
        .unwrap();
    let geom9 = Geometry::new(sp9, places9, ff_limits()).unwrap();
    assert_eq!(geom9.genus(), 3);
    let params9 = HardParams::search(&geom9, 11, limits).unwrap();
    let dec9 = GsDecoder::new(geom9.clone(), params9, limits, ff_limits())
        .unwrap()
        .with_candidate_order(CandidateOrder::Distance);
    let coords9: Vec<Elem<Gf9>> = (0..geom9.dimension())
        .map(|i| Elem::<Gf9>::from_index(((i * 2 + 1) % 9) as u128).unwrap())
        .collect();
    let cw9 = encode(&geom9, &coords9);
    // 11 errors exceeds half the designed distance floor((19-1)/2) = 9!
    let rx9 = corrupt(&cw9, &[0, 2, 5, 7, 9, 12, 15, 17, 20, 23, 26], 3);
    let mut ws9 = dec9.workspace().unwrap();
    let mut out9 = dec9.candidate_list().unwrap();
    let rep9 = dec9.decode_into(&rx9, &mut ws9, &mut out9).unwrap();
    assert!(rep9.candidates() >= 1);
    assert!(out9.iter().any(|c| c.coordinates() == coords9.as_slice()));

    // Erasures on Hermitian GF(9): 4 erasures + 7 errors.
    let rx9_er = corrupt(&cw9, &[0, 1, 2, 3, 5, 8, 11, 14, 17, 20, 23], 4);
    let rep9_er = dec9
        .decode_erasures_into(&rx9_er, &[0, 1, 2, 3], &mut ws9, &mut out9)
        .unwrap();
    assert_eq!(rep9_er.erasures(), 4);
    assert_eq!(rep9_er.active(), 23);
    assert!(out9.iter().any(|c| c.coordinates() == coords9.as_slice()));
}

#[test]
fn elliptic_f5_f7_multipoint_and_hyperelliptic_ramified_f3() {
    let limits = generous_limits();

    // 1. Elliptic curve over F_5: y^2 = x^3 + x + 1 (g = 1), multipoint G = P + Q + R!
    let e5 = curves::elliptic::<Fp5>(
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ONE,
        Elem::<Fp5>::ONE,
        ff_limits(),
    )
    .unwrap()
    .into_field();
    let rat5 = e5.rational_places(ff_limits()).unwrap();
    assert!(rat5.len() >= 9);
    // Pick 3 distinct places for G = P + Q + R, remaining as D!
    let g5 = Divisor::from_place(rat5[0].clone().into_place(), 1)
        .add(&Divisor::from_place(rat5[1].clone().into_place(), 1))
        .unwrap()
        .add(&Divisor::from_place(rat5[2].clone().into_place(), 1))
        .unwrap();
    let d5 = rat5[3..].to_vec();
    let sp5 = e5.riemann_roch_space(&g5, ff_limits()).unwrap();
    let geom5 = Geometry::new(sp5, d5, ff_limits()).unwrap();
    assert_eq!(geom5.genus(), 1);
    assert_eq!(geom5.dimension(), 3);

    let params5 = HardParams::search(&geom5, 1, limits).unwrap();
    let dec5 = GsDecoder::new(geom5.clone(), params5, limits, ff_limits()).unwrap();
    let mut ws5 = dec5.workspace().unwrap();
    let mut out5 = dec5.candidate_list().unwrap();
    for trial in 0u128..6 {
        let rx: Vec<Elem<Fp5>> = (0..geom5.code_length())
            .map(|i| Elem::<Fp5>::from_index((i as u128 * 2 + trial) % 5).unwrap())
            .collect();
        let expected = brute_force_ball(&geom5, &rx, 1);
        dec5.decode_into(&rx, &mut ws5, &mut out5).unwrap();
        let got: Vec<Vec<Elem<Fp5>>> = out5.iter().map(|c| c.coordinates().to_vec()).collect();
        assert_eq!(got, expected, "Elliptic F_5 G=P+Q+R trial {trial}");
    }

    // 2. Elliptic curve over F_7: y^2 = x^3 + 2 (g = 1), check RREF adaptation when
    // anchor_place() != A by constructing a divisor where canonical anchor differs.
    let e7 = curves::elliptic::<Fp7>(
        Elem::<Fp7>::ZERO,
        Elem::<Fp7>::ZERO,
        Elem::<Fp7>::ZERO,
        Elem::<Fp7>::ZERO,
        Elem::<Fp7>::from_residue(2).unwrap(),
        ff_limits(),
    )
    .unwrap()
    .into_field();
    let rat7 = e7.rational_places(ff_limits()).unwrap();
    assert!(rat7.len() >= 9);
    // Multipoint G = 2 P_a + P_b - P_c (signed G!) where P_c has largest PlaceKey in supp(G)
    // so select_anchor picks P_c (which has negative coeff in G!), forcing anchor_place() != A!
    let mut sorted_rat7 = rat7.clone();
    sorted_rat7.sort_by(|a, b| a.key().cmp(b.key()));
    let p_a = sorted_rat7[0].clone().into_place();
    let p_b = sorted_rat7[1].clone().into_place();
    let p_c = sorted_rat7.last().unwrap().clone().into_place();
    let g7 = Divisor::from_place(p_a, 2)
        .add(&Divisor::from_place(p_b, 1))
        .unwrap()
        .sub(&Divisor::from_place(p_c, 1))
        .unwrap();
    let d7 = sorted_rat7[2..sorted_rat7.len() - 1].to_vec();
    let sp7 = e7.riemann_roch_space(&g7, ff_limits()).unwrap();
    let geom7 = Geometry::new(sp7, d7, ff_limits()).unwrap();
    assert_eq!(geom7.divisor_degree(), 2);

    let params7 = HardParams::search(&geom7, 2, limits).unwrap();
    let dec7 = GsDecoder::new(geom7.clone(), params7, limits, ff_limits()).unwrap();
    let coords7: Vec<Elem<Fp7>> = (0..geom7.dimension())
        .map(|i| Elem::<Fp7>::from_index((i as u128 * 3 + 2) % 7).unwrap())
        .collect();
    let cw7 = encode(&geom7, &coords7);
    let rx7 = corrupt(&cw7, &[0, 3], 2);
    let mut ws7 = dec7.workspace().unwrap();
    let mut out7 = dec7.candidate_list().unwrap();
    dec7.decode_into(&rx7, &mut ws7, &mut out7).unwrap();
    let expected7 = brute_force_ball(&geom7, &rx7, 2);
    let got7: Vec<Vec<Elem<Fp7>>> = out7.iter().map(|c| c.coordinates().to_vec()).collect();
    assert_eq!(got7, expected7);
    assert!(got7.contains(&coords7));

    // Also verify Interpolator with global Hasse check on this adapted filtration!
    let offsets7: Vec<usize> = (0..=geom7.code_length()).collect();
    let entries7: Vec<Multiplicity<Fp7>> = rx7
        .iter()
        .map(|&symbol| Multiplicity {
            symbol,
            multiplicity: 2,
        })
        .collect();
    let mat7 = MatrixView::new(&offsets7, &entries7).unwrap();
    let bounds7 = Bounds::for_cost(geom7.genus(), geom7.divisor_degree(), mat7.cost(), 8).unwrap();
    let interp7 = Interpolator::new(geom7.clone(), bounds7, 2, limits, ff_limits()).unwrap();
    let mut iws7 = interp7.workspace().unwrap();
    let mut q7 = interp7.interpolant().unwrap();
    interp7
        .interpolate_into(mat7, bounds7, &mut iws7, &mut q7)
        .unwrap();
    assert!(q7.verify_hasse(mat7).unwrap());
    assert!(verify_global_hasse(&geom7, &q7, mat7));

    // 3. Hyperelliptic ramified curve over F_3: y^2 = x^5 - x + 1 (g = 2, char 3).
    // Ramified infinite place (e = 2) + 6 finite rational places!
    let hyp3_6 = curves::hyperelliptic::<Fp3>(
        Polynomial::<Fp3>::zero(),
        poly_u64::<Fp3>(&[1, 2, 0, 0, 0, 1]), // x^5 - x + 1 over F_3
        ff_limits(),
    )
    .unwrap()
    .into_field();
    assert_eq!(hyp3_6.genus(), 2);
    let inf3_6 = hyp3_6.infinite_places()[0].clone();
    assert_eq!(inf3_6.ramification_index(), 2);
    let p3_all: Vec<_> = hyp3_6
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != inf3_6.key())
        .collect();
    assert_eq!(p3_all.len(), 6);
    let sp_h3 = hyp3_6
        .riemann_roch_space(&Divisor::from_place(inf3_6, 3), ff_limits())
        .unwrap();
    let geom_h3 = Geometry::new(sp_h3, p3_all, ff_limits()).unwrap();
    let params_h3 = HardParams::search(&geom_h3, 1, limits).unwrap();
    let dec_h3 = GsDecoder::new(geom_h3.clone(), params_h3, limits, ff_limits()).unwrap();
    let mut ws_h3 = dec_h3.workspace().unwrap();
    let mut out_h3 = dec_h3.candidate_list().unwrap();
    let coords_h3: Vec<Elem<Fp3>> = (0..geom_h3.dimension())
        .map(|i| Elem::<Fp3>::from_index(((i + 1) % 3) as u128).unwrap())
        .collect();
    let cw_h3 = encode(&geom_h3, &coords_h3);
    let rx_h3 = corrupt(&cw_h3, &[2], 1);
    dec_h3.decode_into(&rx_h3, &mut ws_h3, &mut out_h3).unwrap();
    let expected_h3 = brute_force_ball(&geom_h3, &rx_h3, 1);
    let got_h3: Vec<Vec<Elem<Fp3>>> = out_h3.iter().map(|c| c.coordinates().to_vec()).collect();
    assert_eq!(got_h3, expected_h3);
    assert!(got_h3.contains(&coords_h3));
}

#[test]
fn klein_f8_suzuki_f8_and_gs96_recursive_tower() {
    let limits = generous_limits();

    // 1. Klein quartic over GF(8) (g = 3, 24 rational places).
    let klein = curves::klein_quartic::<Gf8>(ff_limits())
        .unwrap()
        .into_field();
    assert_eq!(klein.genus(), 3);
    let k_inf = klein.infinite_places()[0].clone();
    let k_places: Vec<_> = klein
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != k_inf.key())
        .collect();
    let k_space = klein
        .riemann_roch_space(&Divisor::from_place(k_inf, 6), ff_limits())
        .unwrap();
    let k_geom = Geometry::new(k_space, k_places, ff_limits()).unwrap();
    let k_params = HardParams::search(&k_geom, 8, limits).unwrap();
    let k_dec = GsDecoder::new_binary(k_geom.clone(), k_params, limits, ff_limits())
        .unwrap()
        .with_candidate_order(CandidateOrder::Distance);
    let k_coords: Vec<Elem<Gf8>> = (0..k_geom.dimension())
        .map(|i| Elem::<Gf8>::from_index(((i * 3 + 1) % 8) as u128).unwrap())
        .collect();
    let k_cw = encode(&k_geom, &k_coords);
    let k_rx = corrupt(&k_cw, &[0, 3, 6, 9, 12, 15, 18, 20], 2);
    let mut k_ws = k_dec.workspace().unwrap();
    let mut k_out = k_dec.candidate_list().unwrap();
    let k_rep = k_dec.decode_into(&k_rx, &mut k_ws, &mut k_out).unwrap();
    assert!(k_rep.candidates() >= 1);
    assert!(k_out.iter().any(|c| c.coordinates() == k_coords.as_slice()));

    // 2. Suzuki curve over GF(8) (g = 14, 65 rational places -> n = 64!).
    let suz = curves::suzuki::<Gf8>(ff_limits()).unwrap().into_field();
    assert_eq!(suz.genus(), 14);
    let s_inf = suz.infinite_places()[0].clone();
    let s_places: Vec<_> = suz
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != s_inf.key())
        .collect();
    assert_eq!(s_places.len(), 64);
    let s_space = suz
        .riemann_roch_space(&Divisor::from_place(s_inf, 16), ff_limits())
        .unwrap();
    let s_geom = Geometry::new(s_space, s_places, ff_limits()).unwrap();
    // Designed distance d* = 64 - 16 = 48; test s = 2, l = 4 at radius = 21.
    let s_params = HardParams::search(&s_geom, 21, limits).unwrap();
    let s_dec = GsDecoder::new_binary(s_geom.clone(), s_params, limits, ff_limits())
        .unwrap()
        .with_candidate_order(CandidateOrder::Distance);
    let s_coords: Vec<Elem<Gf8>> = (0..s_geom.dimension())
        .map(|i| Elem::<Gf8>::from_index(((i * 5 + 2) % 8) as u128).unwrap())
        .collect();
    let s_cw = encode(&s_geom, &s_coords);
    let err_pos: Vec<usize> = (0..21).map(|i| (i * 3 + 1) % 64).collect();
    let s_rx = corrupt(&s_cw, &err_pos, 1);
    let mut s_ws = s_dec.workspace().unwrap();
    let mut s_out = s_dec.candidate_list().unwrap();
    let s_rep = s_dec.decode_into(&s_rx, &mut s_ws, &mut s_out).unwrap();
    assert!(s_rep.candidates() >= 1);
    assert!(s_out.iter().any(|c| c.coordinates() == s_coords.as_slice()));

    // 3. GS96 RecursiveTower (`garcia_stichtenoth_wild` over GF(4) at height 2, g = 1, 8 finite pts).
    let tower = curves::garcia_stichtenoth_wild::<Gf4>(2, ff_limits())
        .unwrap()
        .into_field();
    assert!(tower.as_tower().is_some());
    let t_inf = tower.infinite_places()[0].clone();
    let t_places: Vec<_> = tower
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != t_inf.key())
        .collect();
    let t_space = tower
        .riemann_roch_space(&Divisor::from_place(t_inf, 3), ff_limits())
        .unwrap();
    let t_geom = Geometry::new(t_space, t_places, ff_limits()).unwrap();
    let t_params = HardParams::search(&t_geom, 2, limits).unwrap();
    let t_dec = GsDecoder::new_binary(t_geom.clone(), t_params, limits, ff_limits()).unwrap();
    let t_coords: Vec<Elem<Gf4>> = (0..t_geom.dimension())
        .map(|i| Elem::<Gf4>::from_index(((i + 1) % 4) as u128).unwrap())
        .collect();
    let t_cw = encode(&t_geom, &t_coords);
    let t_rx = corrupt(&t_cw, &[1, 4], 1);
    let mut t_ws = t_dec.workspace().unwrap();
    let mut t_out = t_dec.candidate_list().unwrap();
    t_dec.decode_into(&t_rx, &mut t_ws, &mut t_out).unwrap();
    let expected_t = brute_force_ball(&t_geom, &t_rx, 2);
    let got_t: Vec<Vec<Elem<Gf4>>> = t_out.iter().map(|c| c.coordinates().to_vec()).collect();
    assert_eq!(got_t, expected_t);
    assert!(got_t.contains(&t_coords));
}

// ============================================================================
// 3. Adversarial Falsifiers (A = P_0 in D, B_0 > b signed B, nu_0 > 0, S_M = b, Budget::Sum)
// ============================================================================

#[test]
fn falsifier_all_rational_places_in_support_anchor_p0_and_shifted_window() {
    let limits = generous_limits();

    // Projective line over GF(2) has 3 rational places (0, 1, inf) — put ALL 3 in D!
    // Better yet: elliptic curve over GF(2) y^2 + y = x^3 + x + 1 has only 1 rational place,
    // while y^2 + y = x^3 + x has 5 rational places (ALL 5 in D!), and a degree-2 closed place
    // Q2 over irreducible x^2 + x + 1 (over GF(2), y^2 + y = x^3 + x = x + 1 + x = 1 -> splits or stays deg 2).
    // Even simpler and exact: Projective line over F_3 has 4 rational places (0, 1, 2, inf) — put ALL 4 in D!
    // Pick degree-2 closed place Q2 over x^2 + 1 (irreducible over F_3)!
    // G = 1 * Q2 has deg(G) = 2, k = 3, supp(G) = {Q2} disjoint from D (ALL rational places are in D!).
    let p1 = curves::projective_line::<Fp3>().unwrap().into_field();
    let all_rat = p1.rational_places(ff_limits()).unwrap();
    assert_eq!(all_rat.len(), 4);

    // Find a degree-2 closed place Q2 over x^2 + 1.
    let irred = poly_u64::<Fp3>(&[1, 0, 1]); // x^2 + 1 irreducible over F_3
    let q2 = p1.places_over(&irred, ff_limits()).unwrap().pop().unwrap();
    assert_eq!(q2.degree(), 2);

    // Put EVERY rational place of P^1(F_3) into D!
    // Then select_anchor MUST fall back to A = P_0 in D!
    let g = Divisor::from_place(q2, 1); // deg(G) = 2, k = 3, d* = 2
    let sp = p1.riemann_roch_space(&g, ff_limits()).unwrap();
    let geom = Geometry::new(sp, all_rat, ff_limits()).unwrap();

    // (a) Hard GS decoding with A = P_0 in D.
    let params = HardParams::search(&geom, 1, limits).unwrap();
    let dec = GsDecoder::new(geom.clone(), params, limits, ff_limits()).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut out = dec.candidate_list().unwrap();
    for trial in 0u128..9 {
        let rx: Vec<Elem<Fp3>> = (0..4u128)
            .map(|i| Elem::<Fp3>::from_index((i + trial * 2) % 3).unwrap())
            .collect();
        let expected = brute_force_ball(&geom, &rx, 1);
        dec.decode_into(&rx, &mut ws, &mut out).unwrap();
        let got: Vec<Vec<Elem<Fp3>>> = out.iter().map(|c| c.coordinates().to_vec()).collect();
        assert_eq!(got, expected, "A=P_0 in D GS trial {trial}");
    }

    // (b) Interpolator with lowered active Delta < Delta_max exercises the shifted P_0 window!
    let max_bounds = Bounds::new(3, 8);
    let interp = Interpolator::new(geom.clone(), max_bounds, 2, limits, ff_limits()).unwrap();
    let mut iws = interp.workspace().unwrap();
    let mut q = interp.interpolant().unwrap();

    // Small cost = 4 -> active Delta = 3 < max_bounds.degree_bound() = 8!
    let offsets = [0, 1, 2, 3, 4];
    let entries = [
        Multiplicity {
            symbol: Elem::<Fp3>::from_index(1).unwrap(),
            multiplicity: 1,
        },
        Multiplicity {
            symbol: Elem::<Fp3>::from_index(2).unwrap(),
            multiplicity: 1,
        },
        Multiplicity {
            symbol: Elem::<Fp3>::from_index(0).unwrap(),
            multiplicity: 1,
        },
        Multiplicity {
            symbol: Elem::<Fp3>::from_index(1).unwrap(),
            multiplicity: 1,
        },
    ];
    let mat = MatrixView::new(&offsets, &entries).unwrap();
    let lower_bounds = Bounds::new(2, 3);
    let irep = interp
        .interpolate_into(mat, lower_bounds, &mut iws, &mut q)
        .unwrap();
    assert_eq!(irep.certified_degree(), 3);
    assert!(q.verify_hasse(mat).unwrap());
    assert!(verify_global_hasse(&geom, &q, mat));

    // (c) KV decoder with A = P_0 in D and Budget::Cost smaller than ceiling!
    let kv_cfg = Config::new(3, Budget::Cost(12), Assignment::Greedy);
    let kv = KvDecoder::new(geom.clone(), kv_cfg, limits, ff_limits()).unwrap();
    let mut kws = kv.workspace().unwrap();
    let mut kout = kv.candidate_list().unwrap();
    let coords = [
        Elem::<Fp3>::from_index(1).unwrap(),
        Elem::<Fp3>::from_index(2).unwrap(),
        Elem::<Fp3>::from_index(1).unwrap(),
    ];
    let cw = encode(&geom, &coords);
    let mut ll = vec![-5.0_f32; 4 * 3];
    for (i, &sym) in cw.iter().enumerate() {
        let s = usize::try_from(sym.to_index()).unwrap();
        if i == 0 {
            ll[i * 3 + ((s + 1) % 3)] = 0.0;
            ll[i * 3 + s] = -0.2;
        } else {
            ll[i * 3 + s] = 0.0;
        }
    }
    let slab = QarySlab::<Fp3>::from_log_likelihoods(&ll).unwrap();
    kv.decode_into(slab.as_view(), &mut kws, &mut kout).unwrap();
    assert_eq!(kout.get(0).unwrap().coordinates(), coords.as_slice());

    // Also test A = P_0 in D on positive-genus elliptic curve over F_3 (y^2 = x^3 + x^2 + 1 has 6 rational places)!
    let e3 = curves::elliptic::<Fp3>(
        Elem::<Fp3>::ZERO,
        Elem::<Fp3>::ONE,
        Elem::<Fp3>::ZERO,
        Elem::<Fp3>::ZERO,
        Elem::<Fp3>::ONE,
        ff_limits(),
    )
    .unwrap()
    .into_field();
    let rat3 = e3.rational_places(ff_limits()).unwrap();
    assert_eq!(rat3.len(), 6);
    let deg2_place = [
        poly_u64::<Fp3>(&[1, 0, 1]),
        poly_u64::<Fp3>(&[2, 1, 1]),
        poly_u64::<Fp3>(&[2, 2, 1]),
    ]
    .into_iter()
    .flat_map(|irred| e3.places_over(&irred, ff_limits()).unwrap())
    .find(|p| p.degree() == 2)
    .expect("E/F_3 has degree-2 closed places");
    let sp3 = e3
        .riemann_roch_space(&Divisor::from_place(deg2_place, 1), ff_limits())
        .unwrap();
    let geom3 = Geometry::new(sp3, rat3, ff_limits()).unwrap();
    let p3 = HardParams::search(&geom3, 2, limits).unwrap();
    let dec3 = GsDecoder::new(geom3.clone(), p3, limits, ff_limits()).unwrap();
    let mut ws3 = dec3.workspace().unwrap();
    let mut out3 = dec3.candidate_list().unwrap();
    for trial in 0u128..6 {
        let rx3: Vec<Elem<Fp3>> = (0..6u128)
            .map(|i| Elem::<Fp3>::from_index((i * 2 + trial) % 3).unwrap())
            .collect();
        dec3.decode_into(&rx3, &mut ws3, &mut out3).unwrap();
        let expected3 = brute_force_ball(&geom3, &rx3, 2);
        let got3: Vec<Vec<Elem<Fp3>>> = out3.iter().map(|c| c.coordinates().to_vec()).collect();
        assert_eq!(got3, expected3, "genus-1 A=P_0 in D trial {trial}");
    }
}

#[test]
fn falsifier_signed_b_with_b0_gt_b_and_nu0_gt_zero() {
    let limits = generous_limits();

    // 1. Signed B with B_0 > b = deg(B):
    // Hermitian GF(4), n = 8, g = 1, G = 3 P_inf.
    // Pick B = 7 P_0 - 2 P_inf -> deg(B) = 5, B_0 = 7 > b = 5!
    // Check: [-B_0, -B_0 + b + 1) = [-7, -1) is strictly negative!
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let sp = h4
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 3), ff_limits())
        .unwrap();
    let geom = Geometry::new(sp, places.clone(), ff_limits()).unwrap();

    let b_signed = Divisor::from_place(places[0].clone().into_place(), 7)
        .sub(&Divisor::from_place(p_inf, 2))
        .unwrap();
    assert_eq!(b_signed.degree().unwrap(), 5);
    assert_eq!(b_signed.coefficient(places[0].as_place()), 7);

    // Explicit HardParams with s = 1, l = 1, b = 5:
    // deg(B) = 5 -> dim L(B) = 5, deg(B - G) = 2 -> dim L(B - G) = 2? Wait: 5 + 2 = 7 <= 8!
    // Use B = 9 P_0 - 2 P_inf (deg = 7, B_0 = 9 > b = 7) with s = 1, l = 2?
    // Wait: for radius = 0, agree_score = 1 * 8 = 8 > 7!
    // Check dim L(B) + dim L(B - G) + dim L(B - 2G) = 7 + 4 + 1 = 12 > 8!
    // Or s = 2, radius = 2 -> agree = 6, agree_score = 12, b = 11, B = 15 P_0 - 4 P_inf (B_0 = 15 > b = 11)!
    // Check: dim L(B) + dim L(B-G) + dim L(B-2G) + dim L(B-3G) = 11 + 8 + 5 + 2 = 26 > 24!
    let p_inf_ref = h4.infinite_places()[0].clone();
    let b_signed2 = Divisor::from_place(places[0].clone().into_place(), 15)
        .sub(&Divisor::from_place(p_inf_ref, 4))
        .unwrap();
    assert_eq!(b_signed2.degree().unwrap(), 11);
    assert_eq!(b_signed2.coefficient(places[0].as_place()), 15);
    let params_b = HardParams::new(&geom, 2, 2, 3, 11, limits).unwrap();
    let dec_b = GsDecoder::with_divisor_binary(
        geom.clone(),
        b_signed2.clone(),
        params_b,
        limits,
        ff_limits(),
    )
    .unwrap();
    let mut ws_b = dec_b.workspace().unwrap();
    let mut out_b = dec_b.candidate_list().unwrap();
    for trial in 0u128..6 {
        let rx: Vec<Elem<Gf4>> = (0..8u128)
            .map(|i| Elem::<Gf4>::from_index((i * 2 + trial * 3 + 1) % 4).unwrap())
            .collect();
        let expected = brute_force_ball(&geom, &rx, 2);
        dec_b.decode_into(&rx, &mut ws_b, &mut out_b).unwrap();
        let got: Vec<Vec<Elem<Gf4>>> = out_b.iter().map(|c| c.coordinates().to_vec()).collect();
        assert_eq!(got, expected, "Signed B (B_0 > b) trial {trial}");
    }

    // Also test Interpolator::with_divisor with signed B_0 > b + global Hasse check!
    let interp_b =
        Interpolator::with_divisor(geom.clone(), b_signed2, 3, 2, limits, ff_limits()).unwrap();
    let mut iws = interp_b.workspace().unwrap();
    let mut q = interp_b.interpolant().unwrap();
    let offsets: Vec<usize> = (0..=8).collect();
    let entries: Vec<Multiplicity<Gf4>> = (0..8u128)
        .map(|i| Multiplicity {
            symbol: Elem::<Gf4>::from_index((i + 1) % 4).unwrap(),
            multiplicity: 2,
        })
        .collect();
    let mat = MatrixView::new(&offsets, &entries).unwrap();
    interp_b
        .interpolate_into(mat, Bounds::new(3, 11), &mut iws, &mut q)
        .unwrap();
    assert!(q.verify_hasse(mat).unwrap());
    assert!(verify_global_hasse(&geom, &q, mat));

    // 2. nu_0 > 0 (every nonzero f in L(G) vanishes at P_0 even though v_{P_0}(G) == 0!):
    // On an elliptic curve E over F_5 (y^2 = x^3 + x + 1, 9 rational places):
    // Find 2 distinct places Q_a, Q_b and a place P_0 != Q_a, Q_b such that
    // G = 2 Q_a - Q_b has dim L(G) = 1 and its unique basis function vanishes at P_0!
    // Since E has group structure on rational places, for any Q_a != Q_b, L(2 Q_a - Q_b)
    // is 1-dimensional and its unique generator has a single zero at some rational place P_0!
    let e5 = curves::elliptic::<Fp5>(
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ONE,
        Elem::<Fp5>::ONE,
        ff_limits(),
    )
    .unwrap()
    .into_field();
    let rat5 = e5.rational_places(ff_limits()).unwrap();
    let mut found_nu0_gt_0 = None;
    'search: for i in 0..rat5.len() {
        for j in 0..rat5.len() {
            if i == j {
                continue;
            }
            let g_cand = Divisor::from_place(rat5[i].clone().into_place(), 2)
                .sub(&Divisor::from_place(rat5[j].clone().into_place(), 1))
                .unwrap();
            let sp_cand = e5.riemann_roch_space(&g_cand, ff_limits()).unwrap();
            if sp_cand.dimension() != 1 {
                continue;
            }
            let f0 = sp_cand.basis_function(0);
            for (p_idx, p) in rat5.iter().enumerate() {
                if p_idx == i || p_idx == j {
                    continue;
                }
                if f0.valuation(p.as_place()).unwrap() == funcfield::place::Valuation::Finite(1) {
                    let mut d_ordered = vec![p.clone()];
                    for (q_idx, q) in rat5.iter().enumerate() {
                        if q_idx != i && q_idx != j && q_idx != p_idx {
                            d_ordered.push(q.clone());
                        }
                    }
                    found_nu0_gt_0 = Some((sp_cand, d_ordered));
                    break 'search;
                }
            }
        }
    }
    let (sp_nu, d_nu) = found_nu0_gt_0.expect("elliptic F_5 always yields nu_0 = 1 base point");
    let geom_nu = Geometry::new(sp_nu, d_nu, ff_limits()).unwrap();
    let params_nu = HardParams::search(&geom_nu, 2, limits).unwrap();
    let dec_nu = GsDecoder::new(geom_nu.clone(), params_nu, limits, ff_limits()).unwrap();
    let mut ws_nu = dec_nu.workspace().unwrap();
    let mut out_nu = dec_nu.candidate_list().unwrap();
    let target_nu = [Elem::<Fp5>::from_index(3).unwrap()];
    let cw_nu = encode(&geom_nu, &target_nu);
    assert!(cw_nu[0].is_zero(), "f(P_0) == 0 confirms nu_0 > 0");
    let rx_nu = corrupt(&cw_nu, &[0, 4], 2);
    dec_nu.decode_into(&rx_nu, &mut ws_nu, &mut out_nu).unwrap();
    let expected_nu = brute_force_ball(&geom_nu, &rx_nu, 2);
    let got_nu: Vec<Vec<Elem<Fp5>>> = out_nu.iter().map(|c| c.coordinates().to_vec()).collect();
    assert_eq!(got_nu, expected_nu);
    assert!(got_nu.contains(&target_nu.to_vec()));
}

#[test]
fn falsifier_kv_budget_sum4_ceiling_and_sm_eq_b_boundary() {
    let limits = generous_limits();
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let sp = h4
        .riemann_roch_space(&Divisor::from_place(p_inf, 3), ff_limits())
        .unwrap();
    let geom = Geometry::new(sp, places, ff_limits()).unwrap();

    // 1. Budget::Sum(4) with m_max >= 4 MUST prepare exact worst-case cost = 10!
    let cfg_s4 = Config::new(3, Budget::Sum(4), Assignment::Greedy);
    let kv_s4 = KvDecoder::new_binary(geom.clone(), cfg_s4, limits, ff_limits()).unwrap();
    assert_eq!(kv_s4.max_prepared_constraint_cost(), 10);

    // Prepare a valid dense input.
    let coords = [
        Elem::<Gf4>::from_index(1).unwrap(),
        Elem::<Gf4>::from_index(2).unwrap(),
        Elem::<Gf4>::from_index(3).unwrap(),
    ];
    let cw = encode(&geom, &coords);
    let mut ll = vec![-5.0_f32; 8 * 4];
    for (i, &sym) in cw.iter().enumerate() {
        ll[i * 4 + usize::try_from(sym.to_index()).unwrap()] = 0.0;
    }
    let slab = QarySlab::<Gf4>::from_log_likelihoods(&ll).unwrap();
    let mut ws = kv_s4.workspace().unwrap();
    let mut out = kv_s4.candidate_list().unwrap();

    // Explicit matrix with cost == 10 (single entry of mult 4) succeeds!
    let mat10_entries = [Multiplicity {
        symbol: cw[0],
        multiplicity: 4,
    }];
    let mat10_offsets = [0, 1, 1, 1, 1, 1, 1, 1, 1];
    let mat10 = MatrixView::new(&mat10_offsets, &mat10_entries).unwrap();
    assert_eq!(mat10.cost(), 10);
    kv_s4
        .decode_matrix_into(mat10, slab.as_view(), &mut ws, &mut out)
        .unwrap();

    // Explicit matrix with cost == 11 exceeds prepared ceiling 10 -> ResourceLimit (and preserves `out`)!
    let prev_len = out.len();
    let mat11_entries = [
        Multiplicity {
            symbol: cw[0],
            multiplicity: 4,
        },
        Multiplicity {
            symbol: cw[1],
            multiplicity: 1,
        },
    ];
    let mat11_offsets = [0, 1, 2, 2, 2, 2, 2, 2, 2];
    let mat11 = MatrixView::new(&mat11_offsets, &mat11_entries).unwrap();
    assert_eq!(mat11.cost(), 11);
    let err = kv_s4
        .decode_matrix_into(mat11, slab.as_view(), &mut ws, &mut out)
        .expect_err("cost 11 exceeds prepared ceiling 10");
    assert_eq!(
        err,
        Error::ResourceLimit {
            resource: "constraints",
            required: 11,
            limit: 10,
        }
    );
    assert_eq!(out.len(), prev_len);

    // Explicit headroom constructor admits cost == 11 cleanly!
    let kv_hr =
        KvDecoder::with_max_constraint_cost_binary(geom.clone(), cfg_s4, 16, limits, ff_limits())
            .unwrap();
    assert_eq!(kv_hr.max_prepared_constraint_cost(), 16);
    let mut ws_hr = kv_hr.workspace().unwrap();
    kv_hr
        .decode_matrix_into(mat11, slab.as_view(), &mut ws_hr, &mut out)
        .unwrap();

    // 2. Exact S_M == b boundary check (multiplicity_score == certified_degree -> certified: false,
    // while multiplicity_score == certified_degree + 1 -> certified: true!).
    // Use uniform multiplicity 1 matrix matching cw on `b` coordinates and mismatching on `8 - b`:
    let kv_b = KvDecoder::with_max_constraint_cost_binary(
        geom,
        Config::new(3, Budget::Cost(8), Assignment::Greedy)
            .with_uniform_rows(UniformRowPolicy::Assign),
        8,
        limits,
        ff_limits(),
    )
    .unwrap();
    let mut ws_b = kv_b.workspace().unwrap();
    let mut out_b = kv_b.candidate_list().unwrap();
    // Uniform mult 1 across 8 coords -> cost = 8.
    // On Hermitian GF(4) (g=1, d_G=3), dim L(6 P_inf) + dim L(3 P_inf) + dim L(0) = 6 + 3 + 1 = 10 > 8,
    // and at Delta = 5: dim L(5) + dim L(2) = 5 + 2 = 7 <= 8. So certified_degree = 6!
    // Make a matrix agreeing with `cw` on 7 coords (S_M = 7 > 6 -> certified: true)
    // and another agreeing on 6 coords (S_M = 6 == 6 -> if found, certified: false!).
    let mut ent7 = Vec::new();
    let mut ent6 = Vec::new();
    for (i, &sym) in cw.iter().enumerate() {
        let wrong = sym.add(Elem::<Gf4>::ONE);
        ent7.push(Multiplicity {
            symbol: if i == 0 { wrong } else { sym },
            multiplicity: 1,
        });
        ent6.push(Multiplicity {
            symbol: if i < 2 { wrong } else { sym },
            multiplicity: 1,
        });
    }
    let off8: Vec<usize> = (0..=8).collect();
    let m7 = MatrixView::new(&off8, &ent7).unwrap();
    let rep7 = kv_b
        .decode_matrix_into(m7, slab.as_view(), &mut ws_b, &mut out_b)
        .unwrap();
    let b_cert = rep7.certified_degree();
    let cw_cand = out_b
        .iter()
        .find(|c| c.coordinates() == coords.as_slice())
        .expect("S_M = 7 > b_cert must be found");
    assert!(matches!(
        cw_cand.metrics(),
        Metrics::Soft {
            multiplicity_score: 7,
            certified: true,
            ..
        }
    ));
    assert!(7 > b_cert);

    // Also verify impossible likelihood (-inf) excludes a candidate from KV output!
    let mut ll_imp = ll.clone();
    ll_imp[usize::try_from(cw[0].to_index()).unwrap()] = f32::NEG_INFINITY;
    ll_imp[usize::try_from(cw[0].add(Elem::<Gf4>::ONE).to_index()).unwrap()] = 0.0;
    let slab_imp = QarySlab::<Gf4>::from_log_likelihoods(&ll_imp).unwrap();
    kv_b.decode_matrix_into(m7, slab_imp.as_view(), &mut ws_b, &mut out_b)
        .unwrap();
    assert!(
        !out_b.iter().any(|c| c.coordinates() == coords.as_slice()),
        "candidate hitting -inf log-likelihood must be excluded"
    );

    // Check S_M == b_cert boundary directly on every candidate in m6 decode:
    let m6 = MatrixView::new(&off8, &ent6).unwrap();
    let rep6 = kv_b
        .decode_matrix_into(m6, slab.as_view(), &mut ws_b, &mut out_b)
        .unwrap();
    for cand in out_b.iter() {
        if let Metrics::Soft {
            multiplicity_score,
            certified,
            ..
        } = cand.metrics()
        {
            assert_eq!(certified, multiplicity_score > rep6.certified_degree());
        }
    }
}

// ============================================================================
// 4. wchannel noisy BI-AWGN sweep & sequential/parallel batch tests
// ============================================================================

#[test]
fn wchannel_crn_soft_kv_beats_hard_gs_on_klein_f8_and_batch_matches() {
    let limits = generous_limits();
    let klein = curves::klein_quartic::<Gf8>(ff_limits())
        .unwrap()
        .into_field();
    let p_inf = klein.infinite_places()[0].clone();
    let places: Vec<_> = klein
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let n = places.len();
    let sp = klein
        .riemann_roch_space(&Divisor::from_place(p_inf, 6), ff_limits())
        .unwrap();
    let geom = Geometry::new(sp, places, ff_limits()).unwrap();
    let k = geom.dimension();
    let code_rate = (k as f64) / (n as f64);

    let gs_params = HardParams::search(&geom, 8, limits).unwrap();
    let gs_dec = GsDecoder::new_binary(geom.clone(), gs_params, limits, ff_limits())
        .unwrap()
        .with_candidate_order(CandidateOrder::Distance);
    let kv_cfg = Config::new(k, Budget::Cost(48), Assignment::ProportionalFill);
    let kv_dec = KvDecoder::new_binary(geom.clone(), kv_cfg, limits, ff_limits()).unwrap();

    let mut gs_ws = gs_dec.workspace().unwrap();
    let mut gs_out = gs_dec.candidate_list().unwrap();
    let mut kv_ws = kv_dec.workspace().unwrap();
    let mut kv_out = kv_dec.candidate_list().unwrap();

    let master_seed = Seed::new(0xC0DE_5EED_0001_0008);
    let mut tx_bits = vec![0u8; n * 3];
    let mut rx_f32 = vec![0.0_f32; n * 3];
    let mut bit_llrs = vec![0.0_f32; n * 3];
    let mut raw_ll = vec![0.0_f32; n * 8];
    let mut hard_rx = vec![Elem::<Gf8>::ZERO; n];

    let mut gs_fer = 0usize;
    let mut kv_fer = 0usize;
    let mut batch_hard: Vec<Vec<Elem<Gf8>>> = Vec::new();
    let mut batch_slabs: Vec<QarySlab<Gf8>> = Vec::new();

    for frame in 0u64..40 {
        let mut coords = Vec::with_capacity(k);
        let mut st = frame.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(7);
        for _ in 0..k {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            coords.push(Elem::<Gf8>::from_index(u128::from(st % 8)).unwrap());
        }
        let cw = encode(&geom, &coords);
        for (i, &sym) in cw.iter().enumerate() {
            let v = usize::try_from(sym.to_index()).unwrap();
            for b in 0..3 {
                tx_bits[i * 3 + b] = u8::try_from((v >> b) & 1).unwrap();
            }
        }
        let key = master_seed.frame(FrameAddress { link: 1, frame });
        let mut ch = BiAwgn::from_eb_n0_db(key, 1.5, code_rate).unwrap();
        ch.apply_into(Bits::unpacked(&tx_bits), &mut rx_f32)
            .unwrap();
        awgn_llr_into(&rx_f32, ch.variance(), &mut bit_llrs);

        for i in 0..n {
            let (l0, l1, l2) = (bit_llrs[i * 3], bit_llrs[i * 3 + 1], bit_llrs[i * 3 + 2]);
            for s in 0..8usize {
                let mut ll = 0.0_f32;
                if (s & 1) != 0 {
                    ll -= l0;
                }
                if (s & 2) != 0 {
                    ll -= l1;
                }
                if (s & 4) != 0 {
                    ll -= l2;
                }
                raw_ll[i * 8 + s] = ll;
            }
        }
        let slab = QarySlab::<Gf8>::from_log_likelihoods(&raw_ll).unwrap();
        slab.hard_into(&mut hard_rx);

        gs_dec
            .decode_into(&hard_rx, &mut gs_ws, &mut gs_out)
            .unwrap();
        kv_dec
            .decode_into(slab.as_view(), &mut kv_ws, &mut kv_out)
            .unwrap();

        if gs_out.get(0).map(|c| c.coordinates()) != Some(coords.as_slice()) {
            gs_fer += 1;
        }
        if kv_out.get(0).map(|c| c.coordinates()) != Some(coords.as_slice()) {
            kv_fer += 1;
        }
        if frame < 4 {
            batch_hard.push(hard_rx.clone());
            batch_slabs.push(slab);
        }
    }
    assert!(
        kv_fer <= gs_fer,
        "KV FER ({kv_fer}) should be <= GS FER ({gs_fer}) on Klein GF(8)"
    );

    // Sequential (and parallel if enabled) batch decode parity for GsDecoder and KvDecoder!
    let gs_refs: Vec<&[Elem<Gf8>]> = batch_hard.iter().map(Vec::as_slice).collect();
    let mut gs_wss: Vec<Workspace<Gf8>> = (0..4).map(|_| gs_dec.workspace().unwrap()).collect();
    let mut gs_outs_seq: Vec<CandidateList<Gf8>> =
        (0..4).map(|_| gs_dec.candidate_list().unwrap()).collect();
    let mut gs_res_seq: Vec<Result<DecodeReport, Error>> = vec![Err(Error::NoInformation); 4];
    gs_dec.decode_batch_into(&gs_refs, &mut gs_wss, &mut gs_outs_seq, &mut gs_res_seq);
    assert!(gs_res_seq.iter().all(Result::is_ok));

    let kv_views: Vec<_> = batch_slabs.iter().map(QarySlab::as_view).collect();
    let mut kv_wss: Vec<Workspace<Gf8>> = (0..4).map(|_| kv_dec.workspace().unwrap()).collect();
    let mut kv_outs_seq: Vec<CandidateList<Gf8>> =
        (0..4).map(|_| kv_dec.candidate_list().unwrap()).collect();
    let mut kv_res_seq: Vec<Result<DecodeReport, Error>> = vec![Err(Error::NoInformation); 4];
    kv_dec.decode_batch_into(&kv_views, &mut kv_wss, &mut kv_outs_seq, &mut kv_res_seq);
    assert!(kv_res_seq.iter().all(Result::is_ok));

    // Sparse batch sequential (+ parallel).
    let sparse_vecs: Vec<_> = batch_hard
        .iter()
        .map(|rx| {
            let off: Vec<usize> = (0..=n).collect();
            let ent: Vec<SparseSymbol<Gf8>> = rx
                .iter()
                .map(|&symbol| SparseSymbol {
                    symbol,
                    log_likelihood: 0.0,
                })
                .collect();
            let om = vec![Omitted::Background(-4.0); n];
            (off, ent, om)
        })
        .collect();
    let sp_views: Vec<_> = sparse_vecs
        .iter()
        .map(|(o, e, om)| SparseView::new(o, e, om).unwrap())
        .collect();
    let mut sp_outs_seq: Vec<CandidateList<Gf8>> =
        (0..4).map(|_| kv_dec.candidate_list().unwrap()).collect();
    let mut sp_res_seq: Vec<Result<DecodeReport, Error>> = vec![Err(Error::NoInformation); 4];
    kv_dec.decode_sparse_batch_into(&sp_views, &mut kv_wss, &mut sp_outs_seq, &mut sp_res_seq);
    assert!(sp_res_seq.iter().all(Result::is_ok));

    #[cfg(feature = "parallel")]
    {
        let mut gs_outs_par: Vec<CandidateList<Gf8>> =
            (0..4).map(|_| gs_dec.candidate_list().unwrap()).collect();
        let mut gs_res_par: Vec<Result<DecodeReport, Error>> = vec![Err(Error::NoInformation); 4];
        gs_dec.decode_batch_par_into(&gs_refs, &mut gs_wss, &mut gs_outs_par, &mut gs_res_par);
        assert_eq!(gs_res_par, gs_res_seq);
        for (a, b) in gs_outs_seq.iter().zip(gs_outs_par.iter()) {
            assert_eq!(a.len(), b.len());
            for (ca, cb) in a.iter().zip(b.iter()) {
                assert_eq!(ca.coordinates(), cb.coordinates());
                assert_eq!(ca.metrics(), cb.metrics());
            }
        }

        let mut kv_outs_par: Vec<CandidateList<Gf8>> =
            (0..4).map(|_| kv_dec.candidate_list().unwrap()).collect();
        let mut kv_res_par: Vec<Result<DecodeReport, Error>> = vec![Err(Error::NoInformation); 4];
        kv_dec.decode_batch_par_into(&kv_views, &mut kv_wss, &mut kv_outs_par, &mut kv_res_par);
        assert_eq!(kv_res_par, kv_res_seq);

        let mut sp_outs_par: Vec<CandidateList<Gf8>> =
            (0..4).map(|_| kv_dec.candidate_list().unwrap()).collect();
        let mut sp_res_par: Vec<Result<DecodeReport, Error>> = vec![Err(Error::NoInformation); 4];
        kv_dec.decode_sparse_batch_par_into(
            &sp_views,
            &mut kv_wss,
            &mut sp_outs_par,
            &mut sp_res_par,
        );
        assert_eq!(sp_res_par, sp_res_seq);
    }
}

// ============================================================================
// 5. All E4 Errors, Transactional Guarantees, and E3 Panics
// ============================================================================

#[test]
fn geometry_interpolator_gs_and_kv_error_surfaces_and_transactionality() {
    let limits = generous_limits();
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let h4_other = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let other_place = h4_other
        .rational_places(ff_limits())
        .unwrap()
        .pop()
        .unwrap();
    let sp = h4
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 3), ff_limits())
        .unwrap();

    // Geometry::new E4 errors:
    assert!(matches!(
        Geometry::new(sp.clone(), vec![], ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    assert!(matches!(
        Geometry::new(sp.clone(), vec![other_place], ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    assert!(matches!(
        Geometry::new(
            sp.clone(),
            vec![places[0].clone(), places[0].clone()],
            ff_limits()
        ),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // Place in supp(G):
    let p_inf_rat = p_inf.clone().try_into_rational().unwrap();
    assert!(matches!(
        Geometry::new(sp.clone(), vec![p_inf_rat], ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // k == 0 (negative degree divisor):
    let sp0 = h4
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), -1), ff_limits())
        .unwrap();
    assert!(matches!(
        Geometry::new(sp0, places.clone(), ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // Non-injective (n < k):
    assert!(matches!(
        Geometry::new(sp.clone(), places[..2].to_vec(), ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // Non-injective (deg(G) >= n, rank < k): deg(G) = 9 > n = 8, k = 9 > 8 or n = 6, deg(G) = 7, k = 7.
    // Specifically take deg(G) = 8, n = 8, k = 8: check rank of evaluation matrix on Hermitian GF(4):
    // Since x^4 - x = 0 vanishes on all 8 finite places of Hermitian GF(4), (x^4 - x) in L(8 P_inf) is in kernel!
    let sp_noninj = h4
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 8), ff_limits())
        .unwrap();
    assert_eq!(sp_noninj.dimension(), 8);
    assert!(matches!(
        Geometry::new(sp_noninj, places.clone(), ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));

    let geom = Geometry::new(sp, places.clone(), ff_limits()).unwrap();
    assert_eq!(geom.designed_distance(), 5);

    // Interpolator errors + empty Interpolant behavior + transactionality:
    let empty_q = Interpolant::<Gf4>::default();
    assert!(empty_q.is_zero());
    assert_eq!(empty_q.y_degree(), None);
    assert_eq!(empty_q.effective_degree(), None);
    assert_eq!(empty_q.certified_degree(), None);
    assert!(empty_q.y_coefficient_space(0).is_none());
    assert!(empty_q.y_coefficient_coordinates(0).is_none());
    assert!(empty_q.y_coefficient(0).unwrap().is_none());
    assert!(empty_q.target_divisor().unwrap().is_none());
    let empty_mat = MultiplicityMatrix::<Gf4>::with_capacity(8, 0).unwrap();
    assert!(!empty_q.verify_hasse(empty_mat.as_view()).unwrap());

    assert!(matches!(
        Interpolator::new(
            geom.clone(),
            Bounds::new(2, 6),
            5,
            Limits::new(2, 8, 1000, usize::MAX, usize::MAX, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "multiplicity",
            ..
        })
    ));
    assert!(matches!(
        Interpolator::new(
            geom.clone(),
            Bounds::new(5, 6),
            2,
            Limits::new(8, 2, 1000, usize::MAX, usize::MAX, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "y_degree",
            ..
        })
    ));
    assert!(matches!(
        Interpolator::new(
            geom.clone(),
            Bounds::new(2, 6),
            2,
            Limits::new(8, 8, 1000, 1, usize::MAX, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "coefficient_bytes",
            ..
        })
    ));
    assert!(matches!(
        Interpolator::new(
            geom.clone(),
            Bounds::new(2, 6),
            2,
            Limits::new(8, 8, 1000, usize::MAX, 1, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "scratch_bytes",
            ..
        })
    ));
    assert!(matches!(
        Interpolator::with_divisor(
            geom.clone(),
            h4_other.zero_divisor(),
            1,
            1,
            limits,
            ff_limits(),
        ),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    assert!(matches!(
        Interpolator::with_divisor(
            geom.clone(),
            Divisor::from_place(p_inf.clone(), -2),
            1,
            1,
            limits,
            ff_limits(),
        ),
        Err(Error::InvalidCurveGeometry { .. })
    ));

    let interp =
        Interpolator::new(geom.clone(), Bounds::new(2, 6), 1, limits, ff_limits()).unwrap();
    assert_eq!(interp.max_bounds(), Bounds::new(2, 6));
    assert_eq!(interp.max_multiplicity(), 1);
    assert!(interp.basis_dimension(Bounds::new(2, 6)) > 0);
    let mut iws = interp.workspace().unwrap();
    let mut q = interp.interpolant().unwrap();

    // Zero-constraint interpolation succeeds cleanly via fast path!
    let rep0 = interp
        .interpolate_into(empty_mat.as_view(), Bounds::new(2, 6), &mut iws, &mut q)
        .unwrap();
    assert_eq!(rep0.constraints(), 0);
    assert!(!q.is_zero());

    // Error leaves `q` untouched (transactionality)!
    let prev_deg = q.effective_degree();
    let off8: Vec<usize> = (0..=8).collect();
    let ent_m2: Vec<Multiplicity<Gf4>> = (0..8)
        .map(|_| Multiplicity {
            symbol: Elem::<Gf4>::ZERO,
            multiplicity: 2,
        })
        .collect();
    let mat_m2 = MatrixView::new(&off8, &ent_m2).unwrap();
    assert!(matches!(
        interp.interpolate_into(mat_m2, Bounds::new(2, 6), &mut iws, &mut q),
        Err(Error::ResourceLimit {
            resource: "multiplicity",
            ..
        })
    ));
    assert!(matches!(
        interp.interpolate_into(empty_mat.as_view(), Bounds::new(3, 6), &mut iws, &mut q),
        Err(Error::ResourceLimit {
            resource: "y_degree",
            ..
        })
    ));
    assert!(matches!(
        interp.interpolate_into(empty_mat.as_view(), Bounds::new(2, 7), &mut iws, &mut q),
        Err(Error::ResourceLimit {
            resource: "degree_bound",
            ..
        })
    ));
    let ent_m1: Vec<Multiplicity<Gf4>> = (0..8)
        .map(|_| Multiplicity {
            symbol: Elem::<Gf4>::ZERO,
            multiplicity: 1,
        })
        .collect();
    let mat_m1 = MatrixView::new(&off8, &ent_m1).unwrap();
    assert!(matches!(
        interp.interpolate_into(mat_m1, Bounds::new(0, 2), &mut iws, &mut q),
        Err(Error::InsufficientInterpolationSpace { .. })
    ));
    assert_eq!(q.effective_degree(), prev_deg);
    assert!(matches!(
        q.verify_hasse(mat_m2),
        Err(Error::ResourceLimit {
            resource: "multiplicity",
            ..
        })
    ));

    // GsDecoder errors (precision limit, invalid divisor, erasures insufficient support):
    let params = HardParams::search(&geom, 2, limits).unwrap();
    assert!(matches!(
        GsDecoder::new(
            geom.clone(),
            params,
            limits,
            FfLimits::new().with_max_precision(2),
        ),
        Err(Error::ResourceLimit {
            resource: "precision",
            ..
        })
    ));
    assert!(matches!(
        GsDecoder::with_divisor(
            geom.clone(),
            h4_other.zero_divisor(),
            params,
            limits,
            ff_limits(),
        ),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    assert!(matches!(
        GsDecoder::with_divisor(
            geom.clone(),
            Divisor::from_place(p_inf, 1),
            params,
            limits,
            ff_limits(),
        ),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    let dec = GsDecoder::new_binary(geom.clone(), params, limits, ff_limits())
        .unwrap()
        .with_selection(Selection::AllRoots);
    let mut ws = dec.workspace().unwrap();
    let mut out = dec.candidate_list().unwrap();
    let rx = vec![Elem::<Gf4>::ZERO; 8];
    dec.decode_erasures_into(&rx, &[], &mut ws, &mut out)
        .unwrap();
    assert!(matches!(
        dec.decode_erasures_into(&rx, &[0, 1, 2, 3, 4, 5], &mut ws, &mut out),
        Err(Error::InsufficientSupport {
            active: 2,
            dimension: 3
        })
    ));

    // KvDecoder errors (NoInformation, zero y_degree, over-limit max_constraint_cost):
    let kv_cfg = Config::new(3, Budget::Cost(12), Assignment::Greedy);
    assert!(matches!(
        KvDecoder::with_max_constraint_cost(
            geom.clone(),
            kv_cfg,
            100,
            Limits::new(8, 8, 50, usize::MAX, usize::MAX, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "constraints",
            ..
        })
    ));
    let kv = KvDecoder::new_binary(geom, kv_cfg, limits, ff_limits()).unwrap();
    let mut kws = kv.workspace().unwrap();
    let mut kout = kv.candidate_list().unwrap();
    let mut kmat = kv.multiplicity_matrix().unwrap();
    let ll = vec![0.0_f32; 8 * 4]; // all uniform -> NoInformation
    let slab_unif = QarySlab::<Gf4>::from_log_likelihoods(&ll).unwrap();
    assert_eq!(
        kv.assign_into(slab_unif.as_view(), &mut kws, &mut kmat),
        Err(Error::NoInformation)
    );
    assert_eq!(
        kv.decode_matrix_into(
            empty_mat.as_view(),
            slab_unif.as_view(),
            &mut kws,
            &mut kout
        ),
        Err(Error::NoInformation)
    );
    let sp_unif = SparseView::new(&[0; 9], &[], &[Omitted::Background(0.0); 8]).unwrap();
    assert_eq!(
        kv.assign_sparse_into(sp_unif, &mut kws, &mut kmat),
        Err(Error::NoInformation)
    );
    assert_eq!(
        kv.decode_sparse_matrix_into(empty_mat.as_view(), sp_unif, &mut kws, &mut kout),
        Err(Error::NoInformation)
    );
    // CandidateList clear & capacity behavior.
    kout.clear();
    assert!(kout.is_empty());
    assert!(kout.get(0).is_none());
}

#[test]
#[should_panic(expected = "does not match")]
fn gs_decoder_panics_on_mismatched_received_length() {
    let limits = generous_limits();
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let sp = h4
        .riemann_roch_space(&Divisor::from_place(p_inf, 3), ff_limits())
        .unwrap();
    let geom = Geometry::new(sp, places, ff_limits()).unwrap();
    let params = HardParams::search(&geom, 2, limits).unwrap();
    let dec = GsDecoder::new_binary(geom, params, limits, ff_limits()).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut out = dec.candidate_list().unwrap();
    let _ = dec.decode_into(&[Elem::<Gf4>::ZERO; 7], &mut ws, &mut out);
}

#[test]
#[should_panic(expected = "does not match")]
fn kv_decoder_panics_on_mismatched_config_dimension() {
    let limits = generous_limits();
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let sp = h4
        .riemann_roch_space(&Divisor::from_place(p_inf, 3), ff_limits())
        .unwrap();
    let geom = Geometry::new(sp, places, ff_limits()).unwrap();
    let _ = KvDecoder::new_binary(
        geom,
        Config::new(2, Budget::Cost(10), Assignment::Greedy),
        limits,
        ff_limits(),
    );
}

#[test]
#[should_panic(expected = "does not match")]
fn interpolator_panics_on_mismatched_matrix_rows() {
    let limits = generous_limits();
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let sp = h4
        .riemann_roch_space(&Divisor::from_place(p_inf, 3), ff_limits())
        .unwrap();
    let geom = Geometry::new(sp, places, ff_limits()).unwrap();
    let interp = Interpolator::new(geom, Bounds::new(1, 5), 1, limits, ff_limits()).unwrap();
    let mut ws = interp.workspace().unwrap();
    let mut q = interp.interpolant().unwrap();
    let bad = MatrixView::<Gf4>::new(&[0, 0, 0], &[]).unwrap();
    let _ = interp.interpolate_into(bad, Bounds::new(1, 5), &mut ws, &mut q);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn gs_erasures_panics_on_oob_erasure() {
    let limits = generous_limits();
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let sp = h4
        .riemann_roch_space(&Divisor::from_place(p_inf, 3), ff_limits())
        .unwrap();
    let geom = Geometry::new(sp, places, ff_limits()).unwrap();
    let params = HardParams::search(&geom, 2, limits).unwrap();
    let dec = GsDecoder::new_binary(geom, params, limits, ff_limits()).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut out = dec.candidate_list().unwrap();
    let _ = dec.decode_erasures_into(&[Elem::<Gf4>::ZERO; 8], &[8], &mut ws, &mut out);
}

#[test]
#[should_panic(expected = "does not match")]
fn gs_decoder_panics_on_mismatched_geometry_params() {
    let limits = generous_limits();
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let sp1 = h4
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 3), ff_limits())
        .unwrap();
    let sp2 = h4
        .riemann_roch_space(&Divisor::from_place(p_inf, 4), ff_limits())
        .unwrap();
    let g1 = Geometry::new(sp1, places.clone(), ff_limits()).unwrap();
    let g2 = Geometry::new(sp2, places, ff_limits()).unwrap();
    let p2 = HardParams::search(&g2, 1, limits).unwrap();
    let _ = GsDecoder::new(g1, p2, limits, ff_limits());
}

#[test]
fn reports_clones_anchor_tiers_and_additional_error_branches() {
    let limits = generous_limits();

    // 1. Exercise anchor selection priorities (2a) infinite outside D and (2b) small-x probe outside D!
    let p1 = curves::projective_line::<Fp5>().unwrap().into_field();
    let irred = poly_u64::<Fp5>(&[2, 0, 1]); // x^2 + 2 irreducible over F_5
    let q2 = p1.places_over(&irred, ff_limits()).unwrap().pop().unwrap();
    assert_eq!(q2.degree(), 2);
    let sp_q2 = p1
        .riemann_roch_space(&Divisor::from_place(q2, 1), ff_limits())
        .unwrap();
    let all_rat = p1.rational_places(ff_limits()).unwrap(); // 6 places (5 finite + 1 inf)
    let inf_key = p1.infinite_places()[0].key().clone();
    let only_fin: Vec<_> = all_rat
        .iter()
        .filter(|p| p.key() != &inf_key)
        .cloned()
        .collect();
    // Priority (2a): G has no rational places in support, infinite place is outside D!
    let geom_2a = Geometry::new(sp_q2.clone(), only_fin.clone(), ff_limits()).unwrap();
    let interp_2a =
        Interpolator::new(geom_2a.clone(), Bounds::new(1, 5), 1, limits, ff_limits()).unwrap();
    assert_eq!(interp_2a.geometry().code_length(), 5);
    let mut ws_2a = interp_2a.workspace().unwrap();
    let mut q_2a = Interpolant::empty(); // exercise un-preallocated Interpolant::empty()
    let off5: Vec<usize> = (0..=5).collect();
    let ent5: Vec<Multiplicity<Fp5>> = (0..5u128)
        .map(|i| Multiplicity {
            symbol: Elem::<Fp5>::from_index(i).unwrap(),
            multiplicity: 1,
        })
        .collect();
    let mat5 = MatrixView::new(&off5, &ent5).unwrap();
    let irep = interp_2a
        .interpolate_into(mat5, Bounds::new(1, 5), &mut ws_2a, &mut q_2a)
        .unwrap();
    assert_eq!(irep.bounds(), Bounds::new(1, 5));
    assert_eq!(irep.constraints(), 5);
    assert!(irep.effective_degree() <= 5);
    assert!(irep.certified_degree() <= 5);
    assert!(irep.y_degree() <= 1);
    assert!(format!("{q_2a:?}").contains("Interpolant"));
    assert!(q_2a.y_coefficient_space(99).is_none());
    assert!(q_2a.y_coefficient_coordinates(99).is_none());
    assert!(q_2a.y_coefficient(99).unwrap().is_none());
    assert!(q_2a.verify_hasse(mat5).unwrap());
    // Corrupt matrix so verify_hasse returns Ok(false)!
    let bad_ent5: Vec<Multiplicity<Fp5>> = (0..5u128)
        .map(|i| Multiplicity {
            symbol: Elem::<Fp5>::from_index((i + 1) % 5).unwrap(),
            multiplicity: 1,
        })
        .collect();
    let bad_mat5 = MatrixView::new(&off5, &bad_ent5).unwrap();
    // Wait: if q_2a happens to vanish on bad_mat5 by coincidence, try another shift.
    let mut saw_false = !q_2a.verify_hasse(bad_mat5).unwrap();
    if !saw_false {
        let bad2: Vec<Multiplicity<Fp5>> = (0..5u128)
            .map(|i| Multiplicity {
                symbol: Elem::<Fp5>::from_index((i + 2) % 5).unwrap(),
                multiplicity: 1,
            })
            .collect();
        saw_false = !q_2a
            .verify_hasse(MatrixView::new(&off5, &bad2).unwrap())
            .unwrap();
    }
    assert!(saw_false, "verify_hasse must reject unsatisfied matrix");

    // Priority (2b): G has no rational places in support, infinite place IS in D,
    // one finite place is omitted from D so small-x probe finds it!
    let mut with_inf_drop_one = vec![p1.infinite_places()[0].clone().try_into_rational().unwrap()];
    with_inf_drop_one.extend(only_fin[..4].iter().cloned());
    let geom_2b = Geometry::new(sp_q2, with_inf_drop_one, ff_limits()).unwrap();
    let interp_2b = Interpolator::new(geom_2b, Bounds::new(1, 5), 1, limits, ff_limits()).unwrap();
    // Commit into q_2a (which belonged to interp_2a) -> exercises `!same_arc` branch!
    let mut ws_2b = interp_2b.workspace().unwrap();
    interp_2b
        .interpolate_into(mat5, Bounds::new(1, 5), &mut ws_2b, &mut q_2a)
        .unwrap();
    assert!(q_2a.verify_hasse(mat5).unwrap());

    // 2. Test Interpolator::with_divisor limits & max_constraints error & target_divisor!
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let sp = h4
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 3), ff_limits())
        .unwrap();
    let geom = Geometry::new(sp, places, ff_limits()).unwrap();
    let b_div = Divisor::from_place(p_inf, 6);
    assert!(matches!(
        Interpolator::with_divisor(
            geom.clone(),
            b_div.clone(),
            1,
            5,
            Limits::new(2, 8, 1000, usize::MAX, usize::MAX, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "multiplicity",
            ..
        })
    ));
    assert!(matches!(
        Interpolator::with_divisor(
            geom.clone(),
            b_div.clone(),
            5,
            1,
            Limits::new(8, 2, 1000, usize::MAX, usize::MAX, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "y_degree",
            ..
        })
    ));
    assert!(matches!(
        Interpolator::new(
            geom.clone(),
            Bounds::new(1, 6),
            5,
            limits,
            FfLimits::new().with_max_precision(2),
        ),
        Err(Error::ResourceLimit {
            resource: "precision",
            ..
        })
    ));
    // Interpolator with tight max_constraints:
    let tight_c = Limits::new(8, 8, 3, usize::MAX, usize::MAX, 1000, 16);
    let interp_c =
        Interpolator::with_divisor(geom.clone(), b_div, 2, 1, tight_c, ff_limits()).unwrap();
    let mut ws_c = interp_c.workspace().unwrap();
    let mut q_c = interp_c.interpolant().unwrap();
    let off8: Vec<usize> = (0..=8).collect();
    let ent8: Vec<Multiplicity<Gf4>> = (0..8)
        .map(|_| Multiplicity {
            symbol: Elem::<Gf4>::ZERO,
            multiplicity: 1,
        })
        .collect();
    let mat8 = MatrixView::new(&off8, &ent8).unwrap();
    assert!(matches!(
        interp_c.interpolate_into(mat8, Bounds::new(2, 6), &mut ws_c, &mut q_c),
        Err(Error::ResourceLimit {
            resource: "constraints",
            ..
        })
    ));

    // 3. GsDecoder clone (both binary & generic), params, all DecodeReport getters,
    // limits at construction, and erasure NoFeasibleParameters!
    let params = HardParams::search(&geom, 2, limits).unwrap();
    assert!(matches!(
        GsDecoder::new(
            geom.clone(),
            params,
            Limits::new(0, 8, 1000, usize::MAX, usize::MAX, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "multiplicity",
            ..
        })
    ));
    assert!(matches!(
        GsDecoder::new(
            geom.clone(),
            params,
            Limits::new(8, 0, 1000, usize::MAX, usize::MAX, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "y_degree",
            ..
        })
    ));
    assert!(matches!(
        GsDecoder::new(
            geom.clone(),
            params,
            Limits::new(8, 8, 1, usize::MAX, usize::MAX, 1000, 16),
            ff_limits(),
        ),
        Err(Error::ResourceLimit {
            resource: "constraints",
            ..
        })
    ));
    let dec_bin = GsDecoder::new_binary(geom.clone(), params, limits, ff_limits()).unwrap();
    let dec_bin_clone = dec_bin.clone();
    assert_eq!(dec_bin_clone.params(), params);
    let dec_gen = GsDecoder::new(geom.clone(), params, limits, ff_limits()).unwrap();
    let _dec_gen_clone = dec_gen.clone();
    let mut ws = dec_bin_clone.workspace().unwrap();
    let mut out = dec_bin_clone.candidate_list().unwrap();
    let rx = vec![Elem::<Gf4>::ZERO; 8];
    let drep = dec_bin_clone.decode_into(&rx, &mut ws, &mut out).unwrap();
    assert_eq!(drep.active(), 8);
    assert_eq!(drep.erasures(), 0);
    assert_eq!(drep.bounds(), params.bounds());
    assert!(drep.effective_degree() <= params.degree_bound());
    assert!(drep.certified_degree() <= params.degree_bound());
    assert!(drep.y_degree() <= params.y_degree());
    assert!(drep.roots_examined() >= drep.candidates());
    assert!(drep.certified_candidates() <= drep.candidates());
    assert_eq!(drep.assignment(), None);

    // Erasure with active >= k (active = 3) where b_eff >= s * active -> NoFeasibleParameters!
    // Use fixed divisor B of degree 11 with s = 2: active = 5 -> 2*5 = 10 <= 11!
    let b11 = Divisor::from_place(h4.infinite_places()[0].clone(), 11);
    let p11 = HardParams::new(&geom, 2, 2, 3, 11, limits).unwrap();
    let dec11 = GsDecoder::with_divisor(geom.clone(), b11, p11, limits, ff_limits()).unwrap();
    let mut ws11 = dec11.workspace().unwrap();
    let mut out11 = dec11.candidate_list().unwrap();
    assert!(matches!(
        dec11.decode_erasures_into(&rx, &[0, 1, 2], &mut ws11, &mut out11),
        Err(Error::NoFeasibleParameters { active: 5, .. })
    ));

    // 4. KvDecoder generic constructors, config/geometry/clone, max_y_degree == 0,
    // and sparse -inf candidate exclusion!
    let kv_cfg = Config::new(3, Budget::Cost(10), Assignment::Greedy);
    let kv_gen = KvDecoder::new(geom.clone(), kv_cfg, limits, ff_limits()).unwrap();
    let kv_gen_clone = kv_gen.clone();
    assert_eq!(kv_gen_clone.config(), kv_cfg);
    assert_eq!(kv_gen_clone.geometry().code_length(), 8);
    let kv_hr_gen =
        KvDecoder::with_max_constraint_cost(geom.clone(), kv_cfg, 12, limits, ff_limits()).unwrap();
    assert_eq!(kv_hr_gen.max_prepared_constraint_cost(), 12);

    // max_y_degree == 0 rejected on decode!
    let lim_y0 = Limits::new(8, 0, 100, usize::MAX, usize::MAX, 1000, 16);
    let kv_y0 = KvDecoder::new(geom.clone(), kv_cfg, lim_y0, ff_limits()).unwrap();
    let mut ws_y0 = kv_y0.workspace().unwrap();
    let mut out_y0 = kv_y0.candidate_list().unwrap();
    let mut ll = vec![-5.0_f32; 8 * 4];
    for i in 0..8 {
        ll[i * 4] = 0.0;
    }
    let slab0 = QarySlab::<Gf4>::from_log_likelihoods(&ll).unwrap();
    assert!(matches!(
        kv_y0.decode_into(slab0.as_view(), &mut ws_y0, &mut out_y0),
        Err(Error::ResourceLimit {
            resource: "y_degree",
            ..
        })
    ));

    // Sparse -inf exclusion on KvDecoder:
    let mut kws = kv_gen.workspace().unwrap();
    let mut kout = kv_gen.candidate_list().unwrap();
    // All-zero codeword has symbol 0 at coord 0; make symbol 0 impossible (-inf) in sparse view!
    let sp_ent: Vec<SparseSymbol<Gf4>> = (0..8)
        .map(|i| SparseSymbol {
            symbol: if i == 0 {
                Elem::<Gf4>::ONE
            } else {
                Elem::<Gf4>::ZERO
            },
            log_likelihood: 0.0,
        })
        .collect();
    let sp_om = vec![Omitted::Impossible; 8];
    let sp_view = SparseView::new(&off8, &sp_ent, &sp_om).unwrap();
    kv_gen
        .decode_sparse_matrix_into(mat8, sp_view, &mut kws, &mut kout)
        .unwrap();
    assert!(
        !kout
            .iter()
            .any(|c| c.coordinates().iter().all(|e| e.is_zero())),
        "sparse -inf must exclude all-zero candidate"
    );
}

#[test]
fn curve_geometry_anchor_workspace_and_decoder_validation_guards() {
    let limits = generous_limits();

    // 1. Geometry::new rejection branches + accessors on P^1(F_5) and Hermitian GF(4).
    let p1 = funcfield::field::FunctionField::from(
        funcfield::field::RationalField::<Fp5>::new().unwrap(),
    );
    let p1_other = funcfield::field::FunctionField::from(
        funcfield::field::RationalField::<Fp5>::new().unwrap(),
    );
    let all_p1 = p1.rational_places(ff_limits()).unwrap();
    let p_inf = p1.infinite_places()[0].clone();
    let fin_p1: Vec<_> = all_p1
        .iter()
        .filter(|p| p.key() != p_inf.key())
        .cloned()
        .collect();
    let sp2 = p1
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 2), ff_limits())
        .unwrap();

    // Empty places
    assert!(matches!(
        Geometry::new(sp2.clone(), Vec::new(), ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // Place from another FunctionField
    let foreign_place = p1_other
        .rational_places(ff_limits())
        .unwrap()
        .pop()
        .unwrap();
    assert!(matches!(
        Geometry::new(sp2.clone(), vec![foreign_place], ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // Place in supp(G)
    assert!(matches!(
        Geometry::new(
            sp2.clone(),
            vec![p_inf.as_rational().unwrap(), fin_p1[0].clone()],
            ff_limits()
        ),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // Duplicate places
    assert!(matches!(
        Geometry::new(
            sp2.clone(),
            vec![fin_p1[0].clone(), fin_p1[0].clone(), fin_p1[1].clone()],
            ff_limits()
        ),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // dim L(G) == 0 (negative degree divisor G = -P_inf)
    let sp0 = p1
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), -1), ff_limits())
        .unwrap();
    assert!(matches!(
        Geometry::new(sp0, fin_p1.clone(), ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // n < k (3 basis functions, only 2 places)
    assert!(matches!(
        Geometry::new(sp2, vec![fin_p1[0].clone(), fin_p1[1].clone()], ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));
    // deg(G) >= n with non-injective evaluation: on P^1(F_5), G = 5 P_inf (k = 6) vs n = 5? Wait:
    // use elliptic E/F_3 (genus 1, 6 rational places): G = 5 P_inf has deg(G) = 5, k = 5;
    // pick n = 5 finite places on E/F_3 where L(5 P_inf) has a nonzero function vanishing on all 5?
    // Even simpler: on P^1(F_3), deg(G) = 3 (k = 4) -> n = 4 places: on P^1, k = deg+1 so deg < n when k <= n.
    // On Hermitian GF(4) (g = 1, 8 finite places), G = 8 P_inf has deg(G) = 8, k = 8, n = 8:
    // since x^4 - x vanishes at all 8 finite places (and x^4 - x in L(8 P_inf) because v_inf(x) = -2 => v_inf(x^4) = -8!),
    // evaluation on all 8 finite places has rank 7 < 8 = k!
    let h4 = curves::hermitian::<Gf4>(ff_limits()).unwrap().into_field();
    let h_inf = h4.infinite_places()[0].clone();
    let h_fin: Vec<_> = h4
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != h_inf.key())
        .collect();
    let sp_noninj = h4
        .riemann_roch_space(&Divisor::from_place(h_inf.clone(), 8), ff_limits())
        .unwrap();
    assert_eq!(sp_noninj.dimension(), 8);
    assert!(matches!(
        Geometry::new(sp_noninj, h_fin.clone(), ff_limits()),
        Err(Error::InvalidCurveGeometry { .. })
    ));

    // 2. select_anchor branches 2a (infinite place outside D) and 2b (small-x fibre probe):
    //    Use P^1(F_3) with G = Q2 (degree-2 closed place over x^2 + 1, so supp(G) has NO rational places).
    let p1_3 = funcfield::field::FunctionField::from(
        funcfield::field::RationalField::<Fp3>::new().unwrap(),
    );
    let p_inf3 = p1_3.infinite_places()[0].clone();
    let p_inf3_rat = p_inf3.as_rational().unwrap();
    let fin3: Vec<_> = p1_3
        .rational_places(ff_limits())
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf3.key())
        .collect();
    let irred3 = poly_u64::<Fp3>(&[1, 0, 1]);
    let q2 = p1_3
        .places_over(&irred3, ff_limits())
        .unwrap()
        .pop()
        .unwrap();
    let sp_q2 = p1_3
        .riemann_roch_space(&Divisor::from_place(q2, 1), ff_limits())
        .unwrap();

    // 2a: D = 3 finite places (omits P_inf -> select_anchor picks P_inf outside D!)
    let geom_2a = Geometry::new(sp_q2.clone(), fin3.clone(), ff_limits()).unwrap();
    assert_eq!(geom_2a.genus(), 0);
    assert_eq!(geom_2a.divisor_degree(), 2);
    assert_eq!(geom_2a.designed_distance(), 1);
    let _interp_2a = Interpolator::new(geom_2a, Bounds::new(2, 6), 2, limits, ff_limits()).unwrap();

    // 2b: D = [P_inf, fin3[0], fin3[1]] (includes P_inf, omits fin3[2] -> small-x fibre probe picks fin3[2]!)
    let d_2b = vec![p_inf3_rat, fin3[0].clone(), fin3[1].clone()];
    let geom_2b = Geometry::new(sp_q2, d_2b, ff_limits()).unwrap();
    let _interp_2b = Interpolator::new(geom_2b, Bounds::new(2, 6), 2, limits, ff_limits()).unwrap();

    // 3. check_curve_scratch_budget ResourceLimit on Interpolator & GsDecoder + HardParams errors.
    let sp_h = h4
        .riemann_roch_space(&Divisor::from_place(h_inf, 3), ff_limits())
        .unwrap();
    let geom_h = Geometry::new(sp_h, h_fin, ff_limits()).unwrap();
    let tiny_scratch = Limits::new(16, 32, 16_384, 32_000_000, 16, 500_000, 64);
    assert!(matches!(
        Interpolator::new(
            geom_h.clone(),
            Bounds::new(3, 12),
            2,
            tiny_scratch,
            ff_limits()
        ),
        Err(Error::ResourceLimit {
            resource: "scratch_bytes",
            ..
        })
    ));
    let p_h = HardParams::search(&geom_h, 2, limits).unwrap();
    assert!(matches!(
        GsDecoder::new(geom_h.clone(), p_h, tiny_scratch, ff_limits()),
        Err(Error::ResourceLimit {
            resource: "scratch_bytes",
            ..
        })
    ));

    // HardParams::new rejection guards + Bounds::for_cost degree-zero path
    let b_deg0 = Bounds::for_cost(1, 0, 5, 4).unwrap();
    assert!(b_deg0.guaranteed_dimension(1, 0).unwrap() > 5);
    assert!(matches!(
        HardParams::new(&geom_h, 2, limits.max_multiplicity() + 1, 2, 8, limits),
        Err(Error::ResourceLimit {
            resource: "multiplicity",
            ..
        })
    ));
    assert!(matches!(
        HardParams::new(&geom_h, 2, 1, limits.max_y_degree() + 1, 8, limits),
        Err(Error::ResourceLimit {
            resource: "y_degree",
            ..
        })
    ));
    assert!(matches!(
        HardParams::new(&geom_h, 2, 0, 2, 8, limits),
        Err(Error::InsufficientAgreement { .. })
    ));
    assert!(matches!(
        HardParams::new(&geom_h, 2, 2, 1, 2, limits),
        Err(Error::InsufficientInterpolationSpace { .. })
    ));
    assert!(matches!(
        HardParams::new(&geom_h, 2, 1, 4, 20, limits),
        Err(Error::InsufficientAgreement { .. })
    ));

    // 4. KvDecoder error paths: NoInformation (uniform), InvalidReliability (NaN), ImpossibleRow (-inf).
    let kv_cfg = Config::new(3, Budget::Cost(10), Assignment::Greedy);
    let kv = KvDecoder::new(geom_h.clone(), kv_cfg, limits, ff_limits()).unwrap();
    let mut kws = kv.workspace().unwrap();
    let mut kout = kv.candidate_list().unwrap();

    // All-uniform -> NoInformation
    let unif = vec![0.0_f32; 8 * 4];
    let slab_unif = QarySlab::<Gf4>::from_log_likelihoods(&unif).unwrap();
    assert_eq!(
        kv.decode_into(slab_unif.as_view(), &mut kws, &mut kout),
        Err(Error::NoInformation)
    );

    // Unsatisfiable budget (max_mult=1 via limits, n=8, q=4 => max realizable sum = 32 < 999)
    let lim_m1 = Limits::new(1, 32, 16_384, 32_000_000, 64_000_000, 500_000, 64);
    let kv_over = KvDecoder::new(
        geom_h,
        Config::new(3, Budget::Sum(999), Assignment::Greedy),
        lim_m1,
        ff_limits(),
    )
    .unwrap();
    let mut kws_over = kv_over.workspace().unwrap();
    let mut ll_ok = vec![-4.0_f32; 8 * 4];
    for i in 0..8 {
        ll_ok[i * 4] = 0.0;
    }
    let slab_ok = QarySlab::<Gf4>::from_log_likelihoods(&ll_ok).unwrap();
    assert!(matches!(
        kv_over.decode_into(slab_ok.as_view(), &mut kws_over, &mut kout),
        Err(Error::UnsatisfiedAssignmentBudget { .. })
    ));
}
