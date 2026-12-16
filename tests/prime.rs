//! Odd-characteristic and prime-field tests: Mersenne31, Goldilocks (arbitrary and NTT
//! with trivial & non-trivial coset shifts), GF(17), and GF(3) including multiplicity > p.

use butterfly_fft::ntt::NttPlan;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::gs;
use gs_engine::interpolation::{Interpolator, MatrixView, Multiplicity};
use gs_engine::kv::{self, Assignment, Budget, Config, Omitted, SparseSymbol, SparseView};
use gs_engine::params::{GsParams, InterpolationBounds, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::{BivariatePolynomial, Polynomial};
use softmetric::qary::QarySlab;

type Gf3 = FiniteField<3, 1>;
type Gf17 = FiniteField<17, 1>;

fn encode<F: FieldBuffer>(points: &[Elem<F>], msg: &Polynomial<F>) -> Vec<Elem<F>> {
    points.iter().map(|&x| msg.evaluate(x)).collect()
}

fn check_hasse_vanishes<F: FieldBuffer>(
    poly: &BivariatePolynomial<F>,
    points: &[Elem<F>],
    matrix: MatrixView<'_, F>,
) {
    assert!(!poly.is_zero(), "interpolated Q(X, Y) must be nonzero");
    for (coord, &x) in points.iter().enumerate() {
        for entry in matrix.row(coord).expect("valid coord") {
            for total in 0..entry.multiplicity {
                for u in 0..=total {
                    let v = total - u;
                    assert!(
                        poly.hasse_discrepancy(x, entry.symbol, u, v).is_zero(),
                        "Hasse discrepancy ({u}, {v}) nonzero at coord {coord}"
                    );
                }
            }
        }
    }
}

#[test]
fn mersenne31_gs_kv_and_interpolator() {
    let limits = Limits::new(16, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let m = |v: u32| Elem::<Mersenne31>::from_raw(v);
    let points: Vec<_> = (0..12u32).map(|i| m(i * 7 + 3)).collect();
    let domain = EvaluationDomain::<Mersenne31>::arbitrary(points.clone()).unwrap();

    // Use large prime residues near p - 1 to exercise modular subtraction and negation.
    let p_minus_1 = 0x7FFF_FFFE_u32;
    let msg = Polynomial::<Mersenne31>::from_coefficients(&[
        m(p_minus_1),
        m(123_456_789),
        m(0),
        m(p_minus_1 - 41),
    ])
    .unwrap();
    let cw = encode(&points, &msg);

    // 1. Hard GS at Johnson list radius 4 (n=12, k=4 -> radius 4 gives s=1, radius 5 gives s=2..).
    let params = GsParams::search(12, 4, 5, limits).unwrap();
    assert!(params.multiplicity() >= 2);
    let gs_dec = gs::Decoder::new(domain.clone(), params, limits).unwrap();
    let mut rx = cw.clone();
    for pos in [0usize, 3, 5, 8, 11] {
        rx[pos] = rx[pos].add(m(pos as u32 * 1000 + 17));
    }
    let mut gs_ws = gs_dec.workspace().unwrap();
    let mut gs_list = gs_dec.candidate_list().unwrap();
    let gs_rep = gs_dec.decode_into(&rx, &mut gs_ws, &mut gs_list).unwrap();
    assert!(gs_rep.candidates() >= 1);
    assert!(gs_list.iter().any(|c| c.polynomial() == &msg));

    // 2. Soft KV via SparseView (since |M31| = 2^31 - 1).
    let kv_dec = kv::Decoder::new(
        domain.clone(),
        Config::new(4, Budget::Cost(42), Assignment::ProportionalFill),
        limits,
    )
    .unwrap();
    let mut offsets = vec![0usize];
    let mut entries = Vec::new();
    let omitted = vec![Omitted::Impossible; 12];
    for (i, &sym) in cw.iter().enumerate() {
        if i < 4 {
            let wrong = sym.add(m(99));
            let mut row = vec![
                SparseSymbol {
                    symbol: sym,
                    log_likelihood: -0.25,
                },
                SparseSymbol {
                    symbol: wrong,
                    log_likelihood: 0.0,
                },
            ];
            row.sort_by_key(|e| e.symbol.to_index());
            entries.extend_from_slice(&row);
        } else {
            entries.push(SparseSymbol {
                symbol: sym,
                log_likelihood: 0.0,
            });
        }
        offsets.push(entries.len());
    }
    let sparse = SparseView::new(&offsets, &entries, &omitted).unwrap();
    let mut kv_ws = kv_dec.workspace().unwrap();
    let mut kv_list = kv_dec.candidate_list().unwrap();
    let kv_rep = kv_dec
        .decode_sparse_into(sparse, &mut kv_ws, &mut kv_list)
        .unwrap();
    assert!(kv_rep.certified_candidates() >= 1);
    assert_eq!(kv_list.get(0).unwrap().polynomial(), &msg);

    // 3. Nonuniform Interpolator with multi-symbol and empty rows.
    let interp = Interpolator::new(domain, limits).unwrap();
    let mut m_offsets = vec![0usize];
    let mut m_entries = Vec::new();
    for (i, &sym) in cw.iter().enumerate() {
        if i == 1 || i == 7 {
            // Empty rows
        } else if i % 3 == 0 {
            let mut pair = [
                Multiplicity {
                    symbol: sym,
                    multiplicity: 3,
                },
                Multiplicity {
                    symbol: sym.add(m(5)),
                    multiplicity: 1,
                },
            ];
            pair.sort_by_key(|e| e.symbol.to_index());
            m_entries.extend_from_slice(&pair);
        } else {
            m_entries.push(Multiplicity {
                symbol: sym,
                multiplicity: 2,
            });
        }
        m_offsets.push(m_entries.len());
    }
    let view = MatrixView::new(&m_offsets, &m_entries).unwrap();
    let bounds = InterpolationBounds::for_cost(3, view.cost(), 8).unwrap();
    let mut i_ws = interp.workspace().unwrap();
    let mut q = BivariatePolynomial::zero();
    let i_rep = interp
        .interpolate_into(view, bounds, &mut i_ws, &mut q)
        .unwrap();
    assert!(i_rep.weighted_degree() <= bounds.weighted_degree());
    check_hasse_vanishes(&q, interp.points(), view);
    assert!(q.has_root(&msg).unwrap());
}

#[test]
fn goldilocks_arbitrary_and_ntt_coset_shifts() {
    let limits = Limits::new(16, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let gl = |v: u64| Elem::<Goldilocks>::from_raw(v);

    // High-bit Goldilocks coefficients near p = 2^64 - 2^32 + 1.
    let msg = Polynomial::<Goldilocks>::from_coefficients(&[
        gl(0xFFFF_FFFF_0000_0000),
        gl(12_345_678_901),
        gl(42),
        gl(0x8000_0001_0000_0003),
    ])
    .unwrap();

    // Arbitrary domain
    let arb_pts: Vec<_> = (10..22u64).map(|i| gl(i * 101)).collect();
    let arb_dom = EvaluationDomain::<Goldilocks>::arbitrary(arb_pts).unwrap();
    let arb_params = GsParams::search(12, 4, 5, limits).unwrap();
    let arb_dec = gs::Decoder::new(arb_dom, arb_params, limits).unwrap();
    let mut arb_rx = encode(arb_dec.points(), &msg);
    for pos in [0usize, 2, 5, 8, 10] {
        arb_rx[pos] = arb_rx[pos].add(gl(777));
    }
    let mut ws = arb_dec.workspace().unwrap();
    let mut list = arb_dec.candidate_list().unwrap();
    arb_dec.decode_into(&arb_rx, &mut ws, &mut list).unwrap();
    assert!(list.iter().any(|c| c.polynomial() == &msg));

    // NTT domains with both trivial shift=1 and non-trivial coset shifts
    for shift_raw in [1_u64, 7_u64, 0x1234_5678_9ABC_u64] {
        let shift = gl(shift_raw);
        let plan = NttPlan::<Goldilocks>::new(16);
        let gs_params = GsParams::search(16, 4, 7, limits).unwrap();
        let gs_dec = gs::Decoder::new_ntt(plan.clone(), shift, gs_params, limits).unwrap();

        let cw = encode(gs_dec.points(), &msg);
        let mut rx = cw.clone();
        for pos in [0usize, 2, 4, 7, 9, 12, 15] {
            rx[pos] = rx[pos].add(gl(pos as u64 + 13));
        }
        let mut gs_ws = gs_dec.workspace().unwrap();
        let mut gs_list = gs_dec.candidate_list().unwrap();
        gs_dec.decode_into(&rx, &mut gs_ws, &mut gs_list).unwrap();
        assert!(
            gs_list.iter().any(|c| c.polynomial() == &msg),
            "Goldilocks NTT GS failed for shift {shift_raw}"
        );

        // KV NTT sparse decode with non-trivial shift
        let kv_dec = kv::Decoder::new_ntt(
            plan.clone(),
            shift,
            Config::new(4, Budget::Cost(60), Assignment::Greedy),
            limits,
        )
        .unwrap();
        let mut offsets = vec![0usize];
        let mut entries = Vec::new();
        let mut omitted = Vec::new();
        for (i, &sym) in cw.iter().enumerate() {
            if i < 5 {
                let alt = sym.add(gl(55));
                let mut pair = [
                    SparseSymbol {
                        symbol: sym,
                        log_likelihood: -0.2,
                    },
                    SparseSymbol {
                        symbol: alt,
                        log_likelihood: 0.0,
                    },
                ];
                pair.sort_by_key(|s| s.symbol.to_index());
                entries.extend_from_slice(&pair);
            } else {
                entries.push(SparseSymbol {
                    symbol: sym,
                    log_likelihood: 0.0,
                });
            }
            omitted.push(Omitted::Background(-50.0));
            offsets.push(entries.len());
        }
        let sparse = SparseView::new(&offsets, &entries, &omitted).unwrap();
        let mut kv_ws = kv_dec.workspace().unwrap();
        let mut kv_list = kv_dec.candidate_list().unwrap();
        let rep = kv_dec
            .decode_sparse_into(sparse, &mut kv_ws, &mut kv_list)
            .unwrap();
        assert!(rep.certified_candidates() >= 1);
        assert_eq!(kv_list.get(0).unwrap().polynomial(), &msg);

        // Interpolator NTT
        let interp = Interpolator::new_ntt(plan, shift, limits).unwrap();
        let m_off: Vec<usize> = (0..=16).collect();
        let m_ent: Vec<Multiplicity<Goldilocks>> = cw
            .iter()
            .map(|&symbol| Multiplicity {
                symbol,
                multiplicity: 2,
            })
            .collect();
        let m_view = MatrixView::new(&m_off, &m_ent).unwrap();
        let bounds = InterpolationBounds::for_cost(3, m_view.cost(), 6).unwrap();
        let mut i_ws = interp.workspace().unwrap();
        let mut q = BivariatePolynomial::zero();
        interp
            .interpolate_into(m_view, bounds, &mut i_ws, &mut q)
            .unwrap();
        check_hasse_vanishes(&q, interp.points(), m_view);
        assert!(q.has_root(&msg).unwrap());
    }
}

#[test]
fn small_prime_gf3_and_gf17_with_multiplicity_exceeding_characteristic() {
    let limits = Limits::new(32, 32, 4096, 2_000_000, 8_000_000, 100_000, 64);

    // === GF(3), p = 3, m > 3 across Interpolator, gs::Decoder, kv::Decoder ===
    let g3 = |v: u64| Elem::<Gf3>::from_raw(v);
    let pts3 = vec![g3(0), g3(1), g3(2)];
    let dom3 = EvaluationDomain::<Gf3>::arbitrary(pts3.clone()).unwrap();

    // 1a. Interpolator over GF(3) with uniform m = 5 > 3 (exercises Lucas binomials C(5, u) mod 3).
    let msg3 = Polynomial::<Gf3>::from_coefficients(&[g3(2), g3(1)]).unwrap();
    let cw3 = encode(&pts3, &msg3);
    let off3: Vec<usize> = (0..=3).collect();
    let ent3: Vec<Multiplicity<Gf3>> = cw3
        .iter()
        .map(|&symbol| Multiplicity {
            symbol,
            multiplicity: 5,
        })
        .collect();
    let view3 = MatrixView::new(&off3, &ent3).unwrap();
    let bounds3 = InterpolationBounds::for_cost(1, view3.cost(), 8).unwrap();
    let interp3 = Interpolator::new(dom3.clone(), limits).unwrap();
    let mut i_ws3 = interp3.workspace().unwrap();
    let mut q3 = BivariatePolynomial::zero();
    interp3
        .interpolate_into(view3, bounds3, &mut i_ws3, &mut q3)
        .unwrap();
    check_hasse_vanishes(&q3, &pts3, view3);
    assert!(q3.has_root(&msg3).unwrap());

    // 1b. gs::Decoder over GF(3) with explicit s = 4 > 3 (k = 1, n = 3, radius = 1).
    let gs_params3 = GsParams::new(3, 1, 1, 4, 5, 7, limits).unwrap();
    let gs_dec3 = gs::Decoder::new(dom3.clone(), gs_params3, limits).unwrap();
    let const3 = Polynomial::<Gf3>::constant(g3(2)).unwrap();
    let rx3 = [g3(2), g3(1), g3(2)];
    let mut gs_ws3 = gs_dec3.workspace().unwrap();
    let mut gs_list3 = gs_dec3.candidate_list().unwrap();
    gs_dec3
        .decode_into(&rx3, &mut gs_ws3, &mut gs_list3)
        .unwrap();
    assert!(gs_list3.iter().any(|c| c.polynomial() == &const3));

    // 1c. kv::Decoder over GF(3) dense + sparse assigning multiplicity >= 4 > 3.
    let kv_dec3 = kv::Decoder::new(
        dom3,
        Config::new(2, Budget::Sum(14), Assignment::Greedy),
        limits,
    )
    .unwrap();
    let slab3 = QarySlab::<Gf3>::from_probabilities(&[
        0.01, 0.01, 0.98, // coord 0: cw3[0] = 2
        0.98, 0.01, 0.01, // coord 1: cw3[1] = 0
        0.01, 0.98, 0.01, // coord 2: cw3[2] = 1
    ])
    .unwrap();
    let mut kv_ws3 = kv_dec3.workspace().unwrap();
    let mut kv_list3 = kv_dec3.candidate_list().unwrap();
    let kv_rep3 = kv_dec3
        .decode_into(slab3.as_view(), &mut kv_ws3, &mut kv_list3)
        .unwrap();
    assert!(kv_rep3.assignment().maximum_multiplicity() > 3);
    assert_eq!(kv_list3.get(0).unwrap().polynomial(), &msg3);

    // === GF(17), p = 17, m = 18 > 17 ===
    let g17 = |v: u64| Elem::<Gf17>::from_raw(v);
    let pts17_small = vec![g17(0), g17(5), g17(11)];
    let dom17_small = EvaluationDomain::<Gf17>::arbitrary(pts17_small.clone()).unwrap();
    let msg17_small = Polynomial::<Gf17>::from_coefficients(&[g17(4), g17(13)]).unwrap();
    let cw17_small = encode(&pts17_small, &msg17_small);

    // Interpolator with multiplicity 18 > 17 at coord 0 and 2 at coords 1, 2 (cost = 171 + 3 + 3 = 177).
    let off17 = [0, 1, 2, 3];
    let ent17 = [
        Multiplicity {
            symbol: cw17_small[0],
            multiplicity: 18,
        },
        Multiplicity {
            symbol: cw17_small[1],
            multiplicity: 2,
        },
        Multiplicity {
            symbol: cw17_small[2],
            multiplicity: 2,
        },
    ];
    let view17 = MatrixView::new(&off17, &ent17).unwrap();
    let bounds17 = InterpolationBounds::for_cost(1, view17.cost(), 12).unwrap();
    let interp17 = Interpolator::new(dom17_small.clone(), limits).unwrap();
    let mut i_ws17 = interp17.workspace().unwrap();
    let mut q17 = BivariatePolynomial::zero();
    interp17
        .interpolate_into(view17, bounds17, &mut i_ws17, &mut q17)
        .unwrap();
    check_hasse_vanishes(&q17, &pts17_small, view17);
    assert!(q17.has_root(&msg17_small).unwrap());

    // kv::Decoder over GF(17) with Budget::Sum(36) on 2-point peaked input forces m >= 18 > 17.
    let dom17_2 = EvaluationDomain::<Gf17>::arbitrary(vec![g17(1), g17(9)]).unwrap();
    let kv_dec17 = kv::Decoder::new(
        dom17_2,
        Config::new(2, Budget::Sum(36), Assignment::Greedy),
        limits,
    )
    .unwrap();
    let cw17_2 = encode(kv_dec17.points(), &msg17_small);
    let mut ll17 = vec![-10.0_f32; 2 * 17];
    for (row, &sym) in cw17_2.iter().enumerate() {
        ll17[row * 17 + usize::try_from(sym.to_index()).unwrap()] = 0.0;
    }
    let slab17 = QarySlab::<Gf17>::from_log_likelihoods(&ll17).unwrap();
    let mut kv_ws17 = kv_dec17.workspace().unwrap();
    let mut kv_list17 = kv_dec17.candidate_list().unwrap();
    let kv_rep17 = kv_dec17
        .decode_into(slab17.as_view(), &mut kv_ws17, &mut kv_list17)
        .unwrap();
    assert_eq!(kv_rep17.assignment().maximum_multiplicity(), 18);
    assert_eq!(kv_list17.get(0).unwrap().polynomial(), &msg17_small);

    // gs::Decoder over GF(17) with n = 16, k = 5, radius = 6 (s = 2).
    let pts17_16: Vec<_> = (0..16u64).map(g17).collect();
    let dom17_16 = EvaluationDomain::<Gf17>::arbitrary(pts17_16).unwrap();
    let params17 = GsParams::search(16, 5, 6, limits).unwrap();
    let gs_dec17 = gs::Decoder::new(dom17_16, params17, limits).unwrap();
    let msg17_5 =
        Polynomial::<Gf17>::from_coefficients(&[g17(3), g17(14), g17(0), g17(16), g17(7)]).unwrap();
    let mut rx17 = encode(gs_dec17.points(), &msg17_5);
    for pos in [0usize, 3, 6, 9, 12, 15] {
        rx17[pos] = rx17[pos].add(g17(5));
    }
    let mut gs_ws17 = gs_dec17.workspace().unwrap();
    let mut gs_list17 = gs_dec17.candidate_list().unwrap();
    gs_dec17
        .decode_into(&rx17, &mut gs_ws17, &mut gs_list17)
        .unwrap();
    assert!(gs_list17.iter().any(|c| c.polynomial() == &msg17_5));
}
