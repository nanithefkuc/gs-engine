//! Differential re-encoding verification across `Koetter`, `Module`, `UniformReencode`,
//! and `FactoredKvReencode`, plus exhaustive cost-model route selector branch coverage.

use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::gs;
use gs_engine::params::{GsParams, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;

type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;

fn encode<F: FieldBuffer>(points: &[Elem<F>], msg: &Polynomial<F>) -> Vec<Elem<F>> {
    points.iter().map(|&x| msg.evaluate(x)).collect()
}

#[test]
fn public_reencode_scale_smoke() {
    // Runs across all feature configs (including `--no-default-features`).
    let limits = Limits::new(8, 12, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let dom = EvaluationDomain::<Gf8B>::affine_coset(16, Elem::<Gf8B>::from_index(0x5A).unwrap())
        .unwrap();
    let params = GsParams::search(16, 6, 5, limits).unwrap();
    let dec = gs::Decoder::new_binary(dom, params, limits).unwrap();
    let msg = Polynomial::from_coefficients(
        &(0..6u128)
            .map(|i| Elem::<Gf8B>::from_index(i * 11 + 3).unwrap())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut rx = encode(dec.points(), &msg);
    for pos in [1, 4, 7, 10, 13] {
        rx[pos] = rx[pos].add(Elem::<Gf8B>::ONE);
    }
    let mut ws = dec.workspace().unwrap();
    let mut list = dec.candidate_list().unwrap();
    let rep = dec.decode_into(&rx, &mut ws, &mut list).unwrap();
    assert!(rep.candidates() >= 1);
    assert!(list.iter().any(|c| c.polynomial() == &msg));
}

#[cfg(feature = "internals")]
mod internals_reencode {
    use butterfly_fft::ntt::NttPlan;
    use fgf::binary::Rijndael16;
    use fgf::extension::Extension;
    use fgf::prime::{Goldilocks, Mersenne31};
    use gs_engine::internals::{
        GeneralCostKey, InterpolationRoute, KvCostKey, UniformCostKey, decode_gs_with_route,
        decode_kv_matrix_with_route, decode_kv_sparse_with_route, decode_kv_with_route,
        select_general_route, select_kv_route, select_uniform_route,
    };
    use gs_engine::interpolation::{MatrixView, Multiplicity};
    use gs_engine::kv::{self, Assignment, Budget, Config, Omitted, SparseSymbol, SparseView};
    use softmetric::qary::QarySlab;

    use super::*;

    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    fn assert_gs_routes_identical<F: FieldBuffer>(
        dec: &gs::Decoder<F>,
        rx: &[Elem<F>],
        label: &str,
    ) {
        let mut ws = dec.workspace().unwrap();
        let mut lists = [
            dec.candidate_list().unwrap(),
            dec.candidate_list().unwrap(),
            dec.candidate_list().unwrap(),
        ];
        let routes = [
            InterpolationRoute::Koetter,
            InterpolationRoute::Module,
            InterpolationRoute::UniformReencode,
        ];
        let mut reports = Vec::with_capacity(3);
        for (i, &route) in routes.iter().enumerate() {
            let rep = decode_gs_with_route(dec, rx, &mut ws, &mut lists[i], route).unwrap();
            reports.push(rep);
        }

        let extract = |list: &gs_engine::list::CandidateList<F>| -> Vec<_> {
            list.iter()
                .map(|c| (c.polynomial().clone(), c.metrics()))
                .collect()
        };
        let ref_cands = extract(&lists[0]);
        assert!(
            !ref_cands.is_empty(),
            "{label}: expected at least one recovered candidate"
        );
        for idx in 1..3 {
            assert_eq!(
                reports[idx].candidates(),
                reports[0].candidates(),
                "{label} route {idx} candidate count mismatch"
            );
            assert_eq!(
                extract(&lists[idx]),
                ref_cands,
                "{label} route {:?} candidate list mismatch",
                routes[idx]
            );
        }
    }

    #[test]
    fn hard_gs_routes_agree_across_fields_domains_and_rates() {
        let limits = Limits::new(12, 16, 65_536, 4_000_000, 16_000_000, 100_000, 32);

        // 1. GF(2^8): arbitrary, additive subspace, affine coset (medium rate k=6, n=16, r=5 -> s=1..2)
        let msg8_med = Polynomial::from_coefficients(
            &(0..6u128)
                .map(|i| Elem::<Gf8B>::from_index(i * 19 + 5).unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let arb8 = EvaluationDomain::arbitrary(
            (10..26u128)
                .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
                .collect(),
        )
        .unwrap();
        let add8 = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
        let aff8 =
            EvaluationDomain::<Gf8B>::affine_coset(16, Elem::<Gf8B>::from_index(0x42).unwrap())
                .unwrap();
        let p8_med = GsParams::search(16, 6, 5, limits).unwrap();
        for (tag, dec) in [
            (
                "gf8 arb med",
                gs::Decoder::new(arb8, p8_med, limits).unwrap(),
            ),
            (
                "gf8 add med",
                gs::Decoder::new_binary(add8, p8_med, limits).unwrap(),
            ),
            (
                "gf8 aff med",
                gs::Decoder::new_binary(aff8, p8_med, limits).unwrap(),
            ),
        ] {
            let mut rx = encode(dec.points(), &msg8_med);
            for pos in [0, 3, 6, 9, 12] {
                rx[pos] = rx[pos].add(Elem::<Gf8B>::from_index((pos + 1) as u128).unwrap());
            }
            assert_gs_routes_identical(&dec, &rx, tag);
        }

        // High-rate GF(2^8): n=24, k=16, r=4
        let aff_hi = EvaluationDomain::<Gf8B>::arbitrary(
            (1..=24u128)
                .map(|i| Elem::<Gf8B>::from_index(i * 7 % 255 + 1).unwrap())
                .collect(),
        )
        .unwrap();
        let p8_hi = GsParams::search(24, 16, 4, limits).unwrap();
        let dec8_hi = gs::Decoder::new_binary(aff_hi, p8_hi, limits).unwrap();
        let msg8_hi = Polynomial::from_coefficients(
            &(0..16u128)
                .map(|i| Elem::<Gf8B>::from_index(i * 5 + 2).unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut rx8_hi = encode(dec8_hi.points(), &msg8_hi);
        for pos in [2, 8, 14, 20] {
            rx8_hi[pos] = rx8_hi[pos].add(Elem::<Gf8B>::ONE);
        }
        assert_gs_routes_identical(&dec8_hi, &rx8_hi, "gf8 high-rate");

        // Embedded subspace RS(255, 223) high-rate
        let dom255 = EvaluationDomain::arbitrary(
            (1..=255u128)
                .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
                .collect(),
        )
        .unwrap();
        let p255 = GsParams::search(255, 223, 16, limits).unwrap();
        let dec255 = gs::Decoder::new_binary(dom255, p255, limits).unwrap();
        let msg255 = Polynomial::from_coefficients(
            &(0..223u128)
                .map(|i| Elem::<Gf8B>::from_index((i * 13 + 7) % 256).unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut rx255 = encode(dec255.points(), &msg255);
        for pos in (0..255).step_by(16).take(16) {
            rx255[pos] = rx255[pos].add(Elem::<Gf8B>::ONE);
        }
        assert_gs_routes_identical(&dec255, &rx255, "gf8 RS(255, 223)");

        // 2. GF(2^16): arbitrary + additive_subspace (multiplicity s >= 2 geometry at radius=7)
        let msg16 = Polynomial::from_coefficients(
            &(0..5u128)
                .map(|i| Elem::<Gf16>::from_index(i * 313 + 17).unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let p16 = GsParams::search(16, 5, 7, limits).unwrap();
        assert!(p16.multiplicity() >= 2);
        let arb16 = EvaluationDomain::arbitrary(
            (1..=16u128)
                .map(|i| Elem::<Gf16>::from_index(i * 97).unwrap())
                .collect(),
        )
        .unwrap();
        let add16 = EvaluationDomain::<Gf16>::additive_subspace(16).unwrap();
        for (tag, dec16) in [
            ("gf16 arb", gs::Decoder::new(arb16, p16, limits).unwrap()),
            (
                "gf16 add",
                gs::Decoder::new_binary(add16, p16, limits).unwrap(),
            ),
        ] {
            let mut rx16 = encode(dec16.points(), &msg16);
            for pos in [0, 2, 4, 7, 9, 12, 15] {
                rx16[pos] = rx16[pos].add(Elem::<Gf16>::from_index(0x1234).unwrap());
            }
            assert_gs_routes_identical(&dec16, &rx16, tag);
        }

        // 3. Mersenne31 arbitrary
        let dom_m31 = EvaluationDomain::arbitrary(
            (1..=16u32)
                .map(|i| Elem::<Mersenne31>::from_raw(i * 11 + 5))
                .collect(),
        )
        .unwrap();
        let p_m31 = GsParams::search(16, 5, 6, limits).unwrap();
        let dec_m31 = gs::Decoder::new(dom_m31, p_m31, limits).unwrap();
        let msg_m31 = Polynomial::from_coefficients(&[
            Elem::<Mersenne31>::from_raw(9),
            Elem::<Mersenne31>::from_raw(20),
            Elem::<Mersenne31>::from_raw(300),
            Elem::<Mersenne31>::from_raw(4000),
            Elem::<Mersenne31>::from_raw(50_000),
        ])
        .unwrap();
        let mut rx_m31 = encode(dec_m31.points(), &msg_m31);
        for pos in [0, 2, 5, 8, 11, 14] {
            rx_m31[pos] = rx_m31[pos].add(Elem::<Mersenne31>::from_raw(777));
        }
        assert_gs_routes_identical(&dec_m31, &rx_m31, "mersenne31");

        // 4. Goldilocks arbitrary, NTT trivial shift (1), NTT non-trivial coset shift (9)
        let gl_arb = EvaluationDomain::arbitrary(
            (1..=16u64)
                .map(|i| Elem::<Goldilocks>::from_raw(i * 13 + 7))
                .collect(),
        )
        .unwrap();
        let gl_p = GsParams::search(16, 6, 5, limits).unwrap();
        let gl_msg = Polynomial::from_coefficients(
            &(0..6u64)
                .map(|i| Elem::<Goldilocks>::from_raw(i * 101 + 3))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let ntt_1 = gs::Decoder::new_ntt(
            NttPlan::<Goldilocks>::new(16),
            Elem::<Goldilocks>::ONE,
            gl_p,
            limits,
        )
        .unwrap();
        let ntt_coset = gs::Decoder::new_ntt(
            NttPlan::<Goldilocks>::new(16),
            Elem::<Goldilocks>::from_raw(9),
            gl_p,
            limits,
        )
        .unwrap();
        let arb_dec = gs::Decoder::new(gl_arb, gl_p, limits).unwrap();
        for (tag, dec_gl) in [
            ("goldilocks arb", arb_dec),
            ("goldilocks ntt shift=1", ntt_1),
            ("goldilocks ntt coset", ntt_coset),
        ] {
            let mut rx_gl = encode(dec_gl.points(), &gl_msg);
            for pos in [1, 4, 8, 11, 15] {
                rx_gl[pos] = rx_gl[pos].add(Elem::<Goldilocks>::from_raw(12345));
            }
            assert_gs_routes_identical(&dec_gl, &rx_gl, tag);
        }
    }

    fn assert_kv_routes_identical_dense<F: FieldBuffer>(
        dec: &kv::Decoder<F>,
        view: softmetric::qary::QaryView<'_, F>,
        label: &str,
    ) {
        let mut ws = dec.workspace().unwrap();
        let mut lists = [
            dec.candidate_list().unwrap(),
            dec.candidate_list().unwrap(),
            dec.candidate_list().unwrap(),
        ];
        let routes = [
            InterpolationRoute::Koetter,
            InterpolationRoute::Module,
            InterpolationRoute::FactoredKvReencode,
        ];
        for (i, &route) in routes.iter().enumerate() {
            decode_kv_with_route(dec, view, &mut ws, &mut lists[i], route).unwrap();
        }
        let extract = |list: &gs_engine::list::CandidateList<F>| -> Vec<_> {
            list.iter()
                .map(|c| (c.polynomial().clone(), c.metrics()))
                .collect()
        };
        let r0 = extract(&lists[0]);
        assert_eq!(extract(&lists[1]), r0, "{label}: Module != Koetter");
        assert_eq!(
            extract(&lists[2]),
            r0,
            "{label}: FactoredKvReencode != Koetter"
        );
    }

    #[test]
    fn soft_kv_routes_match_on_dominant_j_secondary_symbols_and_under_k_fallback() {
        let limits = Limits::new(12, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);

        // 1. Binary GF(2^8): (a) single-dominant rows on top-k J + (b) secondary symbols on J
        let dom8 = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
        let cfg8 = Config::new(5, Budget::Cost(60), Assignment::Greedy).with_retained_symbols(3);
        let dec8 = kv::Decoder::new_binary(dom8, cfg8, limits).unwrap();
        let msg8 = Polynomial::from_coefficients(
            &(0..5u128)
                .map(|i| Elem::<Gf8B>::from_index(i * 7 + 3).unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let cw8 = encode(dec8.points(), &msg8);

        // (a) Clean top-k coordinates (single dominant symbol inside J), residual soft errors outside J
        let mut ll_a = vec![-8.0_f32; 16 * 256];
        for (coord, &sym) in cw8.iter().enumerate() {
            let s = usize::try_from(sym.to_index()).unwrap();
            if coord >= 10 {
                ll_a[coord * 256 + ((s + 1) % 256)] = 0.0;
                ll_a[coord * 256 + s] = -0.4;
            } else {
                ll_a[coord * 256 + s] = 0.0;
            }
        }
        let slab_a = QarySlab::<Gf8B>::from_log_likelihoods(&ll_a).unwrap();
        assert_kv_routes_identical_dense(&dec8, slab_a.as_view(), "kv_a_single_dominant_j");

        // (b) Explicit secondary symbols ON coordinates inside J (`0..5` carry both true sym and decoy!)
        let mut mat_off = vec![0usize];
        let mut mat_ent = Vec::new();
        for (coord, &sym) in cw8.iter().enumerate() {
            let alt = Elem::<Gf8B>::from_index((sym.to_index() + 5) % 256).unwrap();
            if coord < 5 {
                let mut pair = [
                    Multiplicity {
                        symbol: sym,
                        multiplicity: 3,
                    },
                    Multiplicity {
                        symbol: alt,
                        multiplicity: 1,
                    },
                ];
                pair.sort_by_key(|m| m.symbol.to_index());
                mat_ent.extend_from_slice(&pair);
            } else if coord < 12 {
                mat_ent.push(Multiplicity {
                    symbol: sym,
                    multiplicity: 2,
                });
            } else {
                mat_ent.push(Multiplicity {
                    symbol: alt,
                    multiplicity: 1,
                });
            }
            mat_off.push(mat_ent.len());
        }
        let mat_b = MatrixView::new(&mat_off, &mat_ent).unwrap();
        let mut ws8 = dec8.workspace().unwrap();
        let mut out_k = dec8.candidate_list().unwrap();
        let mut out_m = dec8.candidate_list().unwrap();
        let mut out_r = dec8.candidate_list().unwrap();
        decode_kv_matrix_with_route(
            &dec8,
            mat_b,
            slab_a.as_view(),
            &mut ws8,
            &mut out_k,
            InterpolationRoute::Koetter,
        )
        .unwrap();
        decode_kv_matrix_with_route(
            &dec8,
            mat_b,
            slab_a.as_view(),
            &mut ws8,
            &mut out_m,
            InterpolationRoute::Module,
        )
        .unwrap();
        decode_kv_matrix_with_route(
            &dec8,
            mat_b,
            slab_a.as_view(),
            &mut ws8,
            &mut out_r,
            InterpolationRoute::FactoredKvReencode,
        )
        .unwrap();
        assert_eq!(out_k.get(0).unwrap().polynomial(), &msg8);
        let to_vec = |l: &gs_engine::list::CandidateList<Gf8B>| -> Vec<_> {
            l.iter()
                .map(|c| (c.polynomial().clone(), c.metrics()))
                .collect()
        };
        assert_eq!(to_vec(&out_m), to_vec(&out_k));
        assert_eq!(to_vec(&out_r), to_vec(&out_k));

        // (c) `< k` active rows fallback across Koetter, Module, FactoredKvReencode
        // With k = 5, only 3 active rows -> `FactoredKvReencode` must fall back identically!
        let mut mat_under_off = vec![0usize];
        let mut mat_under_ent = Vec::new();
        for (coord, &sym) in cw8.iter().enumerate() {
            if coord < 3 {
                mat_under_ent.push(Multiplicity {
                    symbol: sym,
                    multiplicity: 2,
                });
            }
            mat_under_off.push(mat_under_ent.len());
        }
        let mat_under = MatrixView::new(&mat_under_off, &mat_under_ent).unwrap();
        for (route, out) in [
            (InterpolationRoute::Koetter, &mut out_k),
            (InterpolationRoute::Module, &mut out_m),
            (InterpolationRoute::FactoredKvReencode, &mut out_r),
        ] {
            decode_kv_matrix_with_route(&dec8, mat_under, slab_a.as_view(), &mut ws8, out, route)
                .unwrap();
        }
        assert_eq!(to_vec(&out_m), to_vec(&out_k));
        assert_eq!(to_vec(&out_r), to_vec(&out_k));

        // 2. Prime NTT Goldilocks sparse KV across all 3 routes including secondary symbols on J
        let plan = NttPlan::<Goldilocks>::new(16);
        let cfg_gl =
            Config::new(5, Budget::Cost(60), Assignment::ProportionalFill).with_retained_symbols(3);
        let dec_gl =
            kv::Decoder::new_ntt(plan, Elem::<Goldilocks>::from_raw(5), cfg_gl, limits).unwrap();
        let msg_gl = Polynomial::from_coefficients(
            &(0..5u64)
                .map(|i| Elem::<Goldilocks>::from_raw(i * 19 + 1))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let cw_gl = encode(dec_gl.points(), &msg_gl);
        let mut sp_off = vec![0usize];
        let mut sp_ent = Vec::new();
        let mut sp_om = Vec::new();
        for (coord, &sym) in cw_gl.iter().enumerate() {
            let decoy = sym.add(Elem::<Goldilocks>::from_raw(3));
            if coord < 3 {
                // Soft on J coordinates too!
                let mut pair = [
                    SparseSymbol {
                        symbol: sym,
                        log_likelihood: 0.0,
                    },
                    SparseSymbol {
                        symbol: decoy,
                        log_likelihood: -0.35,
                    },
                ];
                pair.sort_by_key(|s| s.symbol.to_index());
                sp_ent.extend_from_slice(&pair);
            } else if coord >= 11 {
                let mut pair = [
                    SparseSymbol {
                        symbol: decoy,
                        log_likelihood: 0.0,
                    },
                    SparseSymbol {
                        symbol: sym,
                        log_likelihood: -0.25,
                    },
                ];
                pair.sort_by_key(|s| s.symbol.to_index());
                sp_ent.extend_from_slice(&pair);
            } else {
                sp_ent.push(SparseSymbol {
                    symbol: sym,
                    log_likelihood: 0.0,
                });
            }
            sp_om.push(Omitted::Background(-8.0));
            sp_off.push(sp_ent.len());
        }
        let sp_gl = SparseView::new(&sp_off, &sp_ent, &sp_om).unwrap();
        let mut ws_gl = dec_gl.workspace().unwrap();
        let mut l0 = dec_gl.candidate_list().unwrap();
        let mut l1 = dec_gl.candidate_list().unwrap();
        let mut l2 = dec_gl.candidate_list().unwrap();
        decode_kv_sparse_with_route(
            &dec_gl,
            sp_gl,
            &mut ws_gl,
            &mut l0,
            InterpolationRoute::Koetter,
        )
        .unwrap();
        decode_kv_sparse_with_route(
            &dec_gl,
            sp_gl,
            &mut ws_gl,
            &mut l1,
            InterpolationRoute::Module,
        )
        .unwrap();
        decode_kv_sparse_with_route(
            &dec_gl,
            sp_gl,
            &mut ws_gl,
            &mut l2,
            InterpolationRoute::FactoredKvReencode,
        )
        .unwrap();
        assert_eq!(l0.get(0).unwrap().polynomial(), &msg_gl);
        let extract_gl = |l: &gs_engine::list::CandidateList<Goldilocks>| -> Vec<_> {
            l.iter()
                .map(|c| (c.polynomial().clone(), c.metrics()))
                .collect()
        };
        assert_eq!(extract_gl(&l1), extract_gl(&l0));
        assert_eq!(extract_gl(&l2), extract_gl(&l0));

        // Also check Mersenne31 KV routes via decode_kv_matrix_with_route
        let dom_m31 =
            EvaluationDomain::arbitrary((1..=16u32).map(Elem::<Mersenne31>::from_raw).collect())
                .unwrap();
        let dec_m31 = kv::Decoder::new(dom_m31, cfg_gl, limits).unwrap();
        let msg_m31 = Polynomial::from_coefficients(
            &(1..=5u32)
                .map(Elem::<Mersenne31>::from_raw)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let cw_m31 = encode(dec_m31.points(), &msg_m31);
        let mut m31_off = vec![0usize];
        let mut m31_ent = Vec::new();
        let mut sp31_ent = Vec::new();
        let mut sp31_om = Vec::new();
        for (c, &s) in cw_m31.iter().enumerate() {
            let alt = s.add(Elem::<Mersenne31>::from_raw(2));
            let sym_used = if c >= 12 { alt } else { s };
            m31_ent.push(Multiplicity {
                symbol: sym_used,
                multiplicity: 2,
            });
            m31_off.push(m31_ent.len());
            sp31_ent.push(SparseSymbol {
                symbol: sym_used,
                log_likelihood: 0.0,
            });
            sp31_om.push(Omitted::Background(-8.0));
        }
        let mat31 = MatrixView::new(&m31_off, &m31_ent).unwrap();
        let sp31 = SparseView::new(&m31_off, &sp31_ent, &sp31_om).unwrap();
        let _ = sp31;
        let mut ws31 = dec_m31.workspace().unwrap();
        let mut o0 = dec_m31.candidate_list().unwrap();
        let mut o1 = dec_m31.candidate_list().unwrap();
        let mut o2 = dec_m31.candidate_list().unwrap();
        // Score via decode_kv_sparse_with_route against dense-free sparse view for Mersenne31
        decode_kv_sparse_with_route(
            &dec_m31,
            sp31,
            &mut ws31,
            &mut o0,
            InterpolationRoute::Koetter,
        )
        .unwrap();
        decode_kv_sparse_with_route(
            &dec_m31,
            sp31,
            &mut ws31,
            &mut o1,
            InterpolationRoute::Module,
        )
        .unwrap();
        decode_kv_sparse_with_route(
            &dec_m31,
            sp31,
            &mut ws31,
            &mut o2,
            InterpolationRoute::FactoredKvReencode,
        )
        .unwrap();
        let _ = mat31;
        let ext31 = |l: &gs_engine::list::CandidateList<Mersenne31>| -> Vec<_> {
            l.iter()
                .map(|c| (c.polynomial().clone(), c.metrics()))
                .collect()
        };
        assert_eq!(ext31(&o1), ext31(&o0));
        assert_eq!(ext31(&o2), ext31(&o0));
        assert!(o0.iter().any(|c| c.polynomial() == &msg_m31));
    }

    #[test]
    fn route_selector_decision_boundaries() {
        // select_general_route branches
        assert_eq!(
            select_general_route(GeneralCostKey {
                code_length: 16,
                y_degree: 0,
                constraints: 80,
                has_structured_domain: true,
                uniform_multiplicity: Some(3),
            }),
            InterpolationRoute::Koetter
        );
        assert_eq!(
            select_general_route(GeneralCostKey {
                code_length: 16,
                y_degree: 3,
                constraints: 0,
                has_structured_domain: true,
                uniform_multiplicity: None,
            }),
            InterpolationRoute::Koetter
        );
        assert_eq!(
            select_general_route(GeneralCostKey {
                code_length: 8,
                y_degree: 3,
                constraints: 64,
                has_structured_domain: false,
                uniform_multiplicity: None,
            }),
            InterpolationRoute::Module
        );
        assert_eq!(
            select_general_route(GeneralCostKey {
                code_length: 16,
                y_degree: 2,
                constraints: 24,
                has_structured_domain: true,
                uniform_multiplicity: None,
            }),
            InterpolationRoute::Module
        );
        assert_eq!(
            select_general_route(GeneralCostKey {
                code_length: 16,
                y_degree: 2,
                constraints: 12,
                has_structured_domain: true,
                uniform_multiplicity: Some(2),
            }),
            InterpolationRoute::Module
        );
        assert_eq!(
            select_general_route(GeneralCostKey {
                code_length: 16,
                y_degree: 2,
                constraints: 23,
                has_structured_domain: true,
                uniform_multiplicity: Some(1),
            }),
            InterpolationRoute::Koetter
        );

        // select_uniform_route branches
        assert_eq!(
            select_uniform_route(UniformCostKey {
                code_length: 16,
                dimension: 4,
                multiplicity: 0,
                y_degree: 2,
                has_structured_domain: true,
                can_reencode: true,
            }),
            InterpolationRoute::Koetter
        );
        assert_eq!(
            select_uniform_route(UniformCostKey {
                code_length: 16,
                dimension: 4,
                multiplicity: 2,
                y_degree: 0,
                has_structured_domain: true,
                can_reencode: true,
            }),
            InterpolationRoute::Koetter
        );
        assert_eq!(
            select_uniform_route(UniformCostKey {
                code_length: 16,
                dimension: 4,
                multiplicity: 2,
                y_degree: 2,
                has_structured_domain: false,
                can_reencode: true,
            }),
            InterpolationRoute::UniformReencode
        );
        assert_eq!(
            select_uniform_route(UniformCostKey {
                code_length: 16,
                dimension: 3,
                multiplicity: 2,
                y_degree: 2,
                has_structured_domain: true,
                can_reencode: true,
            }),
            InterpolationRoute::Module
        );
        assert_eq!(
            select_uniform_route(UniformCostKey {
                code_length: 15,
                dimension: 4,
                multiplicity: 3,
                y_degree: 3,
                has_structured_domain: false,
                can_reencode: false,
            }),
            InterpolationRoute::Module
        );
        assert_eq!(
            select_uniform_route(UniformCostKey {
                code_length: 15,
                dimension: 4,
                multiplicity: 1,
                y_degree: 2,
                has_structured_domain: false,
                can_reencode: true,
            }),
            InterpolationRoute::Koetter
        );

        // select_kv_route branches
        assert_eq!(
            select_kv_route(KvCostKey {
                code_length: 16,
                dimension: 5,
                active_rows: 16,
                y_degree: 3,
                constraints: 0,
                has_structured_domain: true,
                element_bytes: 1,
            }),
            InterpolationRoute::Koetter
        );
        assert_eq!(
            select_kv_route(KvCostKey {
                code_length: 16,
                dimension: 5,
                active_rows: 16,
                y_degree: 0,
                constraints: 60,
                has_structured_domain: true,
                element_bytes: 1,
            }),
            InterpolationRoute::Koetter
        );
        assert_eq!(
            select_kv_route(KvCostKey {
                code_length: 16,
                dimension: 4,
                active_rows: 9,
                y_degree: 3,
                constraints: 48,
                has_structured_domain: false,
                element_bytes: 1,
            }),
            InterpolationRoute::FactoredKvReencode
        );
        // Active rows <= k + 4 falls through to Module (>= 64 constraints)
        assert_eq!(
            select_kv_route(KvCostKey {
                code_length: 16,
                dimension: 4,
                active_rows: 8,
                y_degree: 3,
                constraints: 64,
                has_structured_domain: false,
                element_bytes: 1,
            }),
            InterpolationRoute::Module
        );
        // Structured domain + full active_rows + constraints >= 24 -> Module
        assert_eq!(
            select_kv_route(KvCostKey {
                code_length: 16,
                dimension: 3,
                active_rows: 16,
                y_degree: 2,
                constraints: 24,
                has_structured_domain: true,
                element_bytes: 1,
            }),
            InterpolationRoute::Module
        );
        // Narrow field with active_rows > KV_REENCODE_MAX_ACTIVE_ROWS (24) routes to Module.
        assert_eq!(
            select_kv_route(KvCostKey {
                code_length: 63,
                dimension: 31,
                active_rows: 63,
                y_degree: 3,
                constraints: 250,
                has_structured_domain: false,
                element_bytes: 1,
            }),
            InterpolationRoute::Module
        );
        // Wide field (`element_bytes >= 4`) retains FactoredKvReencode on long codes.
        assert_eq!(
            select_kv_route(KvCostKey {
                code_length: 64,
                dimension: 32,
                active_rows: 64,
                y_degree: 3,
                constraints: 250,
                has_structured_domain: true,
                element_bytes: 8,
            }),
            InterpolationRoute::FactoredKvReencode
        );
        // Structured domain with active_rows < code_length and constraints < 30 -> Koetter
        assert_eq!(
            select_kv_route(KvCostKey {
                code_length: 16,
                dimension: 3,
                active_rows: 15,
                y_degree: 2,
                constraints: 24,
                has_structured_domain: true,
                element_bytes: 1,
            }),
            InterpolationRoute::Koetter
        );
    }
}
