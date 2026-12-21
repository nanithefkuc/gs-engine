//! Steady-state zero heap allocation tests for GS, KV, and Interpolator paths.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use butterfly_fft::ntt::NttPlan;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::gs;
use gs_engine::interpolation::{Interpolator, MatrixView, Multiplicity};
use gs_engine::kv::{self, Assignment, Budget, Config, Omitted, SparseSymbol, SparseView};
use gs_engine::params::{GsParams, InterpolationBounds, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::{BivariatePolynomial, Polynomial};
use softmetric::qary::QarySlab;

type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY:
        // MEMORY VALIDITY & ALIGNMENT
        // SINCE: `GlobalAlloc::alloc` guarantees `layout` has nonzero size and valid
        // power-of-two alignment, and callers treat null as allocation failure.
        // THUS: Forwarding `layout` unchanged to `std::alloc::System::alloc` is sound.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            ALLOCATIONS.with(|count| {
                if let Some(current) = count.get() {
                    count.set(Some(current + 1));
                }
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY & ALIGNMENT
        // SINCE: `GlobalAlloc::dealloc` requires `ptr` to have been allocated by
        // `Self::alloc` (which delegates directly to `System.alloc`) with `layout`.
        // THUS: Forwarding `(ptr, layout)` unchanged to `std::alloc::System::dealloc` is sound.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_allocations<F: FnMut()>(mut operation: F) -> usize {
    ALLOCATIONS.set(Some(0));
    operation();
    ALLOCATIONS.replace(None).expect("counter initialized")
}

fn warm_backend<F: FieldBuffer>() {
    let _ = std::hint::black_box(fgf::backend_for::<F>());
}

fn encode<F: FieldBuffer>(points: &[Elem<F>], msg: &Polynomial<F>) -> Vec<Elem<F>> {
    points.iter().map(|&x| msg.evaluate(x)).collect()
}

fn corrupt<F: FieldBuffer>(cw: &[Elem<F>], positions: &[usize]) -> Vec<Elem<F>> {
    let mut out = cw.to_vec();
    for &p in positions {
        out[p] = out[p].add(Elem::<F>::ONE);
    }
    out
}

fn check_gs_zero_alloc<F: FieldBuffer>(
    decoder: &gs::Decoder<F>,
    msg_a: &Polynomial<F>,
    msg_b: &Polynomial<F>,
    errs_a: &[usize],
    errs_b: &[usize],
    label: &str,
) {
    warm_backend::<F>();
    let rx_a = corrupt(&encode(decoder.points(), msg_a), errs_a);
    let rx_b = corrupt(&encode(decoder.points(), msg_b), errs_b);
    let rx_c = corrupt(&encode(decoder.points(), msg_a), errs_b);

    let mut ws = decoder.workspace().expect("ws");
    let mut list = decoder.candidate_list().expect("list");

    // Warm multiple rounds so any ping-pong root scratch & vector capacities settle.
    for _ in 0..2 {
        decoder
            .decode_into(&rx_a, &mut ws, &mut list)
            .expect("warm a");
        decoder
            .decode_into(&rx_b, &mut ws, &mut list)
            .expect("warm b");
    }

    let allocs = count_allocations(|| {
        let rep = decoder
            .decode_into(&rx_c, &mut ws, &mut list)
            .expect("steady");
        assert!(rep.candidates() >= 1);
    });
    assert_eq!(allocs, 0, "{label}: steady-state decode allocated");
    assert!(list.iter().any(|c| c.polynomial() == msg_a));
}

#[test]
fn gs_steady_state_routes_and_erasures_do_not_allocate() {
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);

    // 1. Small arbitrary GF(2^8) -> Koetter route (`n < 16`, `total_cost < 64`)
    let pts_small: Vec<Elem<Gf8B>> = (1_u128..=8)
        .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
        .collect();
    let dom_small = EvaluationDomain::arbitrary(pts_small).unwrap();
    let params_small = GsParams::search(8, 3, 2, limits).unwrap();
    let dec_koetter = gs::Decoder::new(dom_small, params_small, limits).unwrap();
    let msg_k1 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(1).unwrap(),
        Elem::<Gf8B>::from_index(3).unwrap(),
        Elem::<Gf8B>::from_index(5).unwrap(),
    ])
    .unwrap();
    let msg_k2 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(9).unwrap(),
        Elem::<Gf8B>::from_index(17).unwrap(),
        Elem::<Gf8B>::from_index(33).unwrap(),
    ])
    .unwrap();
    check_gs_zero_alloc(
        &dec_koetter,
        &msg_k1,
        &msg_k2,
        &[0, 4],
        &[2, 6],
        "gs_koetter",
    );

    // 2. Binary subspace k = 2 -> Module route (`k < 4`, `has_structured_domain`, `n = 16`)
    let dom_mod = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let params_mod = GsParams::search(16, 2, 10, limits).unwrap();
    let dec_mod = gs::Decoder::new_binary(dom_mod, params_mod, limits).unwrap();
    let msg_m1 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(7).unwrap(),
        Elem::<Gf8B>::from_index(11).unwrap(),
    ])
    .unwrap();
    let msg_m2 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(21).unwrap(),
        Elem::<Gf8B>::from_index(45).unwrap(),
    ])
    .unwrap();
    check_gs_zero_alloc(
        &dec_mod,
        &msg_m1,
        &msg_m2,
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        &[1, 3, 5, 7, 9, 11, 12, 13, 14, 15],
        "gs_module",
    );

    // 3. Binary subspace k = 5, radius = 6 -> UniformReencode route (`s*l >= 4`, `k >= 4`, `n >= 16`)
    let dom_re = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let params_re = GsParams::search(16, 5, 6, limits).unwrap();
    let dec_re = gs::Decoder::new_binary(dom_re, params_re, limits).unwrap();
    let msg_r1 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(2).unwrap(),
        Elem::<Gf8B>::from_index(4).unwrap(),
        Elem::<Gf8B>::from_index(8).unwrap(),
        Elem::<Gf8B>::from_index(16).unwrap(),
        Elem::<Gf8B>::from_index(32).unwrap(),
    ])
    .unwrap();
    let msg_r2 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(3).unwrap(),
        Elem::<Gf8B>::from_index(6).unwrap(),
        Elem::<Gf8B>::from_index(12).unwrap(),
        Elem::<Gf8B>::from_index(24).unwrap(),
        Elem::<Gf8B>::from_index(48).unwrap(),
    ])
    .unwrap();
    check_gs_zero_alloc(
        &dec_re,
        &msg_r1,
        &msg_r2,
        &[0, 3, 5, 8, 11, 14],
        &[1, 2, 6, 9, 12, 15],
        "gs_uniform_reencode_binary",
    );

    // 4. Goldilocks NTT coset (`s = 2, l = 2, sl = 4` -> `UniformReencode`, unique root at depth 0)
    let ntt_plan = NttPlan::<Goldilocks>::new(16);
    let params_ntt = GsParams::new(16, 6, 5, 2, 2, 21, limits).unwrap();
    let dec_ntt = gs::Decoder::new_ntt(
        ntt_plan,
        Elem::<Goldilocks>::from_raw(5),
        params_ntt,
        limits,
    )
    .unwrap();
    let g1 = Polynomial::<Goldilocks>::from_coefficients(&[
        Elem::<Goldilocks>::from_raw(1),
        Elem::<Goldilocks>::from_raw(2),
        Elem::<Goldilocks>::from_raw(3),
        Elem::<Goldilocks>::from_raw(4),
        Elem::<Goldilocks>::from_raw(5),
        Elem::<Goldilocks>::from_raw(6),
    ])
    .unwrap();
    let g2 = Polynomial::<Goldilocks>::from_coefficients(&[
        Elem::<Goldilocks>::from_raw(9),
        Elem::<Goldilocks>::from_raw(8),
        Elem::<Goldilocks>::from_raw(7),
        Elem::<Goldilocks>::from_raw(6),
        Elem::<Goldilocks>::from_raw(5),
        Elem::<Goldilocks>::from_raw(4),
    ])
    .unwrap();
    check_gs_zero_alloc(
        &dec_ntt,
        &g1,
        &g2,
        &[0, 3, 6, 9],
        &[1, 4, 7, 10],
        "gs_ntt_reencode",
    );

    // 5. GS Erasure decoding on changed frame + changed erasure positions
    let params_er = GsParams::search(16, 5, 4, limits).unwrap();
    let dec_er = gs::Decoder::new_binary(
        EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap(),
        params_er,
        limits,
    )
    .unwrap();
    let er_rx1 = corrupt(&encode(dec_er.points(), &msg_r1), &[0, 2, 5, 9, 13]);
    let er_rx2 = corrupt(&encode(dec_er.points(), &msg_r2), &[1, 4, 7, 11, 15]);
    let mut er_ws = dec_er.workspace().unwrap();
    let mut er_list = dec_er.candidate_list().unwrap();
    for _ in 0..2 {
        dec_er
            .decode_erasures_into(&er_rx1, &[0, 2, 8], &mut er_ws, &mut er_list)
            .unwrap();
        dec_er
            .decode_erasures_into(&er_rx2, &[1, 4, 10], &mut er_ws, &mut er_list)
            .unwrap();
    }
    let er_allocs = count_allocations(|| {
        dec_er
            .decode_erasures_into(&er_rx1, &[2, 5, 14], &mut er_ws, &mut er_list)
            .unwrap();
    });
    assert_eq!(er_allocs, 0, "gs_erasures: steady-state allocated");
    assert!(er_list.iter().any(|c| c.polynomial() == &msg_r1));

    // 6. GS Erasure decoding hitting `UniformReencode` (active = 20, k = 6, radius = 9)
    let dom24 = EvaluationDomain::<Gf8B>::arbitrary(
        (1..=24u128)
            .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
            .collect(),
    )
    .unwrap();
    let params24 = GsParams::search(24, 6, 9, limits).unwrap();
    let dec24 = gs::Decoder::new_binary(dom24, params24, limits).unwrap();
    let msg6_a = Polynomial::<Gf8B>::from_coefficients(
        &(0..6u128)
            .map(|i| Elem::<Gf8B>::from_index(i * 11 + 3).unwrap())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let msg6_b = Polynomial::<Gf8B>::from_coefficients(
        &(0..6u128)
            .map(|i| Elem::<Gf8B>::from_index(i * 13 + 7).unwrap())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let er24_a = corrupt(
        &encode(dec24.points(), &msg6_a),
        &[1, 3, 5, 7, 9, 11, 13, 15, 17],
    );
    let er24_b = corrupt(
        &encode(dec24.points(), &msg6_b),
        &[2, 4, 6, 8, 10, 14, 16, 18, 20],
    );
    let mut ws24 = dec24.workspace().unwrap();
    let mut list24 = dec24.candidate_list().unwrap();
    for _ in 0..2 {
        for (rx, er) in [
            (&er24_a, [0usize, 4, 8, 12]),
            (&er24_b, [1, 5, 9, 23]),
            (&er24_a, [0, 6, 12, 23]),
            (&er24_b, [3, 7, 11, 15]),
            (&er24_a, [2, 8, 14, 22]),
            (&er24_b, [1, 3, 5, 21]),
        ] {
            dec24
                .decode_erasures_into(rx, &er, &mut ws24, &mut list24)
                .unwrap();
        }
    }
    let er24_allocs = count_allocations(|| {
        dec24
            .decode_erasures_into(&er24_a, &[0, 4, 10, 20], &mut ws24, &mut list24)
            .unwrap();
    });
    assert_eq!(
        er24_allocs, 0,
        "gs_erasures_reencode: steady-state allocated"
    );
    assert!(list24.iter().any(|c| c.polynomial() == &msg6_a));
}

#[test]
fn kv_assign_and_decode_routes_do_not_allocate() {
    warm_backend::<Gf8B>();
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);

    // Prepare n = 16, k = 5 binary KV decoder (FactoredKvReencode triggers for active > k + 4 and cost >= 48)
    let domain = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let msg1 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(4).unwrap(),
        Elem::<Gf8B>::from_index(12).unwrap(),
        Elem::<Gf8B>::from_index(1).unwrap(),
        Elem::<Gf8B>::from_index(9).unwrap(),
        Elem::<Gf8B>::from_index(17).unwrap(),
    ])
    .unwrap();
    let msg2 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(8).unwrap(),
        Elem::<Gf8B>::from_index(3).unwrap(),
        Elem::<Gf8B>::from_index(25).unwrap(),
        Elem::<Gf8B>::from_index(14).unwrap(),
        Elem::<Gf8B>::from_index(2).unwrap(),
    ])
    .unwrap();

    let build_inputs = |msg: &Polynomial<Gf8B>, soft_idxs: &[usize], err_idxs: &[usize]| {
        let cw = encode(domain.points(), msg);
        let mut dense_ll = vec![-8.0_f32; 16 * 256];
        let mut offsets = vec![0usize];
        let mut entries = Vec::new();
        let mut omitted = Vec::new();
        for (i, &sym) in cw.iter().enumerate() {
            let s_idx = usize::try_from(sym.to_index()).unwrap();
            let err_shift = if err_idxs.contains(&i) { 7 } else { 0 };
            let dom_idx = (s_idx + err_shift) % 256;
            let alt_idx = (dom_idx + 1) % 256;
            let dom_sym = Elem::<Gf8B>::from_index(dom_idx as u128).unwrap();
            let alt_sym = Elem::<Gf8B>::from_index(alt_idx as u128).unwrap();
            if soft_idxs.contains(&i) {
                dense_ll[i * 256 + alt_idx] = 0.0;
                dense_ll[i * 256 + dom_idx] = -0.3;
                let mut row = vec![
                    SparseSymbol {
                        symbol: dom_sym,
                        log_likelihood: -0.3,
                    },
                    SparseSymbol {
                        symbol: alt_sym,
                        log_likelihood: 0.0,
                    },
                ];
                row.sort_by_key(|s| s.symbol.to_index());
                entries.extend_from_slice(&row);
            } else {
                dense_ll[i * 256 + dom_idx] = 0.0;
                entries.push(SparseSymbol {
                    symbol: dom_sym,
                    log_likelihood: 0.0,
                });
            }
            omitted.push(Omitted::Background(-8.0));
            offsets.push(entries.len());
        }
        (
            QarySlab::<Gf8B>::from_log_likelihoods(&dense_ll).unwrap(),
            offsets,
            entries,
            omitted,
        )
    };

    let (slab1, off1, ent1, om1) = build_inputs(&msg1, &[0, 2, 5, 9], &[]);
    let (slab2, off2, ent2, om2) = build_inputs(&msg2, &[1, 4, 7, 12], &[]);
    let warmup_cases = [
        build_inputs(&msg1, &[0, 1, 2, 3], &[]),
        build_inputs(&msg2, &[4, 5, 6, 7], &[]),
        build_inputs(&msg1, &[0, 2, 4, 6], &[]),
        build_inputs(&msg2, &[1, 3, 5, 7], &[]),
        build_inputs(&msg1, &[8, 9, 10, 11], &[]),
        build_inputs(&msg2, &[12, 13, 14, 15], &[]),
        build_inputs(&msg1, &[0, 4, 8, 12], &[]),
        build_inputs(&msg2, &[1, 5, 9, 13], &[]),
        build_inputs(&msg1, &[2, 5, 8, 11], &[]),
        build_inputs(&msg2, &[3, 7, 11, 15], &[]),
        build_inputs(&msg1, &[1, 6, 11, 14], &[]),
        build_inputs(&msg2, &[2, 7, 12, 15], &[]),
    ];
    let (slab3, off3, ent3, om3) = build_inputs(&msg2, &[3, 6, 10, 14], &[]);
    let sp1 = SparseView::new(&off1, &ent1, &om1).unwrap();
    let sp2 = SparseView::new(&off2, &ent2, &om2).unwrap();
    let sp_warmups: Vec<_> = warmup_cases
        .iter()
        .map(|(_, o, e, om)| SparseView::new(o, e, om).unwrap())
        .collect();
    let sp3 = SparseView::new(&off3, &ent3, &om3).unwrap();

    for assignment in [
        Assignment::Greedy,
        Assignment::Proportional,
        Assignment::ProportionalFill,
    ] {
        let cfg = Config::new(5, Budget::Cost(60), assignment).with_retained_symbols(4);
        let dec = kv::Decoder::new_binary(domain.clone(), cfg, limits).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut mat = dec.multiplicity_matrix().unwrap();
        let mut list = dec.candidate_list().unwrap();

        for _ in 0..2 {
            dec.assign_into(slab1.as_view(), &mut ws, &mut mat).unwrap();
            dec.assign_into(slab2.as_view(), &mut ws, &mut mat).unwrap();
            dec.assign_sparse_into(sp1, &mut ws, &mut mat).unwrap();
            dec.assign_sparse_into(sp2, &mut ws, &mut mat).unwrap();
            for ((slab_w, _, _, _), &sp_w) in warmup_cases.iter().zip(&sp_warmups) {
                dec.assign_into(slab_w.as_view(), &mut ws, &mut mat)
                    .unwrap();
                dec.assign_sparse_into(sp_w, &mut ws, &mut mat).unwrap();
            }
        }
        assert_eq!(
            count_allocations(|| {
                dec.assign_into(slab3.as_view(), &mut ws, &mut mat).unwrap();
            }),
            0,
            "kv assign_into steady-state allocated for {assignment:?}"
        );
        assert_eq!(
            count_allocations(|| {
                dec.assign_sparse_into(sp3, &mut ws, &mut mat).unwrap();
            }),
            0,
            "kv assign_sparse_into steady-state allocated for {assignment:?}"
        );

        for _ in 0..2 {
            dec.decode_into(slab1.as_view(), &mut ws, &mut list)
                .unwrap();
            dec.decode_into(slab2.as_view(), &mut ws, &mut list)
                .unwrap();
            dec.decode_sparse_into(sp1, &mut ws, &mut list).unwrap();
            dec.decode_sparse_into(sp2, &mut ws, &mut list).unwrap();
            for ((slab_w, _, _, _), &sp_w) in warmup_cases.iter().zip(&sp_warmups) {
                dec.decode_into(slab_w.as_view(), &mut ws, &mut list)
                    .unwrap();
                dec.decode_sparse_into(sp_w, &mut ws, &mut list).unwrap();
            }
        }
        assert_eq!(
            count_allocations(|| {
                dec.decode_into(slab3.as_view(), &mut ws, &mut list)
                    .unwrap();
            }),
            0,
            "kv decode_into steady-state allocated for {assignment:?}"
        );
        assert_eq!(list.get(0).unwrap().polynomial(), &msg2);

        assert_eq!(
            count_allocations(|| {
                dec.decode_sparse_into(sp3, &mut ws, &mut list).unwrap();
            }),
            0,
            "kv decode_sparse_into steady-state allocated for {assignment:?}"
        );
        assert_eq!(list.get(0).unwrap().polynomial(), &msg2);

        dec.assign_into(slab3.as_view(), &mut ws, &mut mat).unwrap();
        let mat_view = mat.as_view();
        assert_eq!(
            count_allocations(|| {
                dec.decode_matrix_into(mat_view, slab3.as_view(), &mut ws, &mut list)
                    .unwrap();
            }),
            0,
            "kv decode_matrix_into steady-state allocated for {assignment:?}"
        );
        assert_eq!(list.get(0).unwrap().polynomial(), &msg2);
        assert_eq!(
            count_allocations(|| {
                dec.decode_sparse_matrix_into(mat_view, sp3, &mut ws, &mut list)
                    .unwrap();
            }),
            0,
            "kv decode_sparse_matrix_into steady-state allocated for {assignment:?}"
        );
        assert_eq!(list.get(0).unwrap().polynomial(), &msg2);
    }

    // Explicit Prime-field KV Koetter/Module routes without reencode (`k = 3 < 4`)
    warm_backend::<Mersenne31>();
    let m_pts: Vec<Elem<Mersenne31>> = (1_u32..=10).map(Elem::<Mersenne31>::from_raw).collect();
    let m_dom = EvaluationDomain::arbitrary(m_pts).unwrap();
    let m_dec = kv::Decoder::new(
        m_dom,
        Config::new(3, Budget::Sum(16), Assignment::Greedy),
        limits,
    )
    .unwrap();
    let m_msg1 = Polynomial::<Mersenne31>::from_coefficients(&[
        Elem::<Mersenne31>::from_raw(5),
        Elem::<Mersenne31>::from_raw(9),
        Elem::<Mersenne31>::from_raw(2),
    ])
    .unwrap();
    let m_msg2 = Polynomial::<Mersenne31>::from_coefficients(&[
        Elem::<Mersenne31>::from_raw(12),
        Elem::<Mersenne31>::from_raw(4),
        Elem::<Mersenne31>::from_raw(7),
    ])
    .unwrap();
    let build_m_sparse = |msg: &Polynomial<Mersenne31>, alt_pos: usize| {
        let cw = encode(m_dec.points(), msg);
        let mut offsets = vec![0usize];
        let mut entries = Vec::new();
        for (i, &sym) in cw.iter().enumerate() {
            if i == alt_pos {
                entries.push(SparseSymbol {
                    symbol: sym,
                    log_likelihood: -0.2,
                });
                entries.push(SparseSymbol {
                    symbol: sym.add(Elem::<Mersenne31>::ONE),
                    log_likelihood: 0.0,
                });
            } else {
                entries.push(SparseSymbol {
                    symbol: sym,
                    log_likelihood: 0.0,
                });
            }
            offsets.push(entries.len());
        }
        (offsets, entries, vec![Omitted::Impossible; 10])
    };
    let (mo1, me1, mom1) = build_m_sparse(&m_msg1, 1);
    let (mo2, me2, mom2) = build_m_sparse(&m_msg2, 4);
    let (mo3, me3, mom3) = build_m_sparse(&m_msg1, 7);
    let msp1 = SparseView::new(&mo1, &me1, &mom1).unwrap();
    let msp2 = SparseView::new(&mo2, &me2, &mom2).unwrap();
    let msp3 = SparseView::new(&mo3, &me3, &mom3).unwrap();

    let mut m_ws = m_dec.workspace().unwrap();
    let mut m_list = m_dec.candidate_list().unwrap();
    for _ in 0..2 {
        m_dec
            .decode_sparse_into(msp1, &mut m_ws, &mut m_list)
            .unwrap();
        m_dec
            .decode_sparse_into(msp2, &mut m_ws, &mut m_list)
            .unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            m_dec
                .decode_sparse_into(msp3, &mut m_ws, &mut m_list)
                .unwrap();
        }),
        0,
        "prime kv steady-state allocated"
    );
    assert_eq!(m_list.get(0).unwrap().polynomial(), &m_msg1);
}

#[test]
fn interpolator_koetter_and_module_routes_do_not_allocate() {
    warm_backend::<Gf8B>();
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);

    let make_matrix = |seed_offset: u128| {
        let mut offsets = vec![0usize];
        let mut entries = Vec::new();
        for i in 0..16usize {
            let s0 = Elem::<Gf8B>::from_index((i as u128 * 7 + seed_offset) % 256).unwrap();
            let s1 = Elem::<Gf8B>::from_index((i as u128 * 13 + seed_offset + 5) % 256).unwrap();
            if i < 4 {
                let mut pair = [
                    Multiplicity {
                        symbol: s0,
                        multiplicity: 2,
                    },
                    Multiplicity {
                        symbol: s1,
                        multiplicity: 1,
                    },
                ];
                pair.sort_by_key(|m| m.symbol.to_index());
                entries.extend_from_slice(&pair);
            } else {
                entries.push(Multiplicity {
                    symbol: s0,
                    multiplicity: 2,
                });
            }
            offsets.push(entries.len());
        }
        (offsets, entries)
    };

    // High-cost structured domain -> Module route (`constraints >= 24`, `n = 16`)
    let dom = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let interp_mod = Interpolator::new_binary(dom, limits).unwrap();
    let (o1, e1) = make_matrix(1);
    let (o2, e2) = make_matrix(31);
    let (o3, e3) = make_matrix(73);
    let m1 = MatrixView::new(&o1, &e1).unwrap();
    let m2 = MatrixView::new(&o2, &e2).unwrap();
    let m3 = MatrixView::new(&o3, &e3).unwrap();
    let bounds = InterpolationBounds::for_cost(3, m1.cost(), 8).unwrap();

    let mut ws = interp_mod.workspace().unwrap();
    let mut out = BivariatePolynomial::zero();
    for _ in 0..2 {
        interp_mod
            .interpolate_into(m1, bounds, &mut ws, &mut out)
            .unwrap();
        interp_mod
            .interpolate_into(m2, bounds, &mut ws, &mut out)
            .unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            interp_mod
                .interpolate_into(m3, bounds, &mut ws, &mut out)
                .unwrap();
        }),
        0,
        "interpolator module steady-state allocated"
    );

    // Low-cost arbitrary domain -> Koetter route (`constraints < 64`, arbitrary)
    let pts_small: Vec<Elem<Gf8B>> = (1_u128..=6)
        .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
        .collect();
    let dom_small = EvaluationDomain::arbitrary(pts_small).unwrap();
    let interp_k = Interpolator::new(dom_small, limits).unwrap();
    let build_small = |shift: u128| {
        let mut offsets = vec![0usize];
        let mut entries = Vec::new();
        for i in 0..6usize {
            entries.push(Multiplicity {
                symbol: Elem::<Gf8B>::from_index((i as u128 * 9 + shift) % 256).unwrap(),
                multiplicity: if i % 2 == 0 { 2 } else { 1 },
            });
            offsets.push(entries.len());
        }
        (offsets, entries)
    };
    let (ko1, ke1) = build_small(1);
    let (ko2, ke2) = build_small(11);
    let (ko3, ke3) = build_small(29);
    let km1 = MatrixView::new(&ko1, &ke1).unwrap();
    let km2 = MatrixView::new(&ko2, &ke2).unwrap();
    let km3 = MatrixView::new(&ko3, &ke3).unwrap();
    let k_bounds = InterpolationBounds::for_cost(2, km1.cost(), 6).unwrap();

    let mut k_ws = interp_k.workspace().unwrap();
    let mut k_out = BivariatePolynomial::zero();
    for _ in 0..2 {
        interp_k
            .interpolate_into(km1, k_bounds, &mut k_ws, &mut k_out)
            .unwrap();
        interp_k
            .interpolate_into(km2, k_bounds, &mut k_ws, &mut k_out)
            .unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            interp_k
                .interpolate_into(km3, k_bounds, &mut k_ws, &mut k_out)
                .unwrap();
        }),
        0,
        "interpolator koetter steady-state allocated"
    );
}

#[cfg(feature = "internals")]
#[test]
fn explicit_internal_routes_do_not_allocate() {
    use gs_engine::internals::{
        InterpolationRoute, decode_gs_with_route, decode_kv_with_route, interpolate_with_route,
    };

    warm_backend::<Gf8B>();
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let domain = EvaluationDomain::<Gf8B>::additive_subspace(16).unwrap();
    let params = GsParams::search(16, 5, 6, limits).unwrap();
    let gs_dec = gs::Decoder::new_binary(domain.clone(), params, limits).unwrap();

    let msg1 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(1).unwrap(),
        Elem::<Gf8B>::from_index(2).unwrap(),
        Elem::<Gf8B>::from_index(3).unwrap(),
        Elem::<Gf8B>::from_index(4).unwrap(),
        Elem::<Gf8B>::from_index(5).unwrap(),
    ])
    .unwrap();
    let msg2 = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(9).unwrap(),
        Elem::<Gf8B>::from_index(8).unwrap(),
        Elem::<Gf8B>::from_index(7).unwrap(),
        Elem::<Gf8B>::from_index(6).unwrap(),
        Elem::<Gf8B>::from_index(5).unwrap(),
    ])
    .unwrap();
    let rx1 = corrupt(&encode(gs_dec.points(), &msg1), &[0, 3, 6, 9, 12, 15]);
    let rx2 = corrupt(&encode(gs_dec.points(), &msg2), &[1, 4, 7, 10, 13, 14]);
    let rx3 = corrupt(&encode(gs_dec.points(), &msg1), &[2, 5, 8, 11, 14, 15]);

    for route in [
        InterpolationRoute::Koetter,
        InterpolationRoute::Module,
        InterpolationRoute::UniformReencode,
    ] {
        let mut ws = gs_dec.workspace().unwrap();
        let mut list = gs_dec.candidate_list().unwrap();
        for _ in 0..2 {
            decode_gs_with_route(&gs_dec, &rx1, &mut ws, &mut list, route).unwrap();
            decode_gs_with_route(&gs_dec, &rx2, &mut ws, &mut list, route).unwrap();
        }
        assert_eq!(
            count_allocations(|| {
                decode_gs_with_route(&gs_dec, &rx3, &mut ws, &mut list, route).unwrap();
            }),
            0,
            "forced GS route {route:?} allocated"
        );
    }

    // Explicit KV routes (Koetter, Module, FactoredKvReencode)
    let kv_dec = kv::Decoder::new_binary(
        domain.clone(),
        Config::new(5, Budget::Cost(60), Assignment::Greedy).with_retained_symbols(3),
        limits,
    )
    .unwrap();
    let build_qary = |msg: &Polynomial<Gf8B>, noisy: &[usize], errs: &[usize]| {
        let cw = encode(kv_dec.points(), msg);
        let mut ll = vec![-8.0_f32; 16 * 256];
        for (i, &sym) in cw.iter().enumerate() {
            let s = usize::try_from(sym.to_index()).unwrap();
            let dom_idx = (s + if errs.contains(&i) { 11 } else { 0 }) % 256;
            if noisy.contains(&i) {
                ll[i * 256 + ((dom_idx + 1) % 256)] = 0.0;
                ll[i * 256 + dom_idx] = -0.25;
            } else {
                ll[i * 256 + dom_idx] = 0.0;
            }
        }
        QarySlab::<Gf8B>::from_log_likelihoods(&ll).unwrap()
    };
    let q1 = build_qary(&msg1, &[0, 4, 8, 12], &[]);
    let q2 = build_qary(&msg2, &[1, 5, 9, 13], &[]);
    let q_warmups = [
        build_qary(&msg1, &[0, 1, 2, 3], &[]),
        build_qary(&msg2, &[4, 5, 6, 7], &[]),
        build_qary(&msg1, &[8, 9, 10, 11], &[]),
        build_qary(&msg2, &[12, 13, 14, 15], &[]),
        build_qary(&msg1, &[0, 2, 4, 6], &[]),
        build_qary(&msg2, &[1, 3, 5, 7], &[]),
        build_qary(&msg1, &[8, 10, 12, 14], &[]),
        build_qary(&msg2, &[9, 11, 13, 15], &[]),
        build_qary(&msg1, &[2, 5, 8, 11], &[]),
        build_qary(&msg2, &[3, 7, 11, 15], &[]),
    ];
    let q3 = build_qary(&msg1, &[2, 6, 10, 14], &[]);
    for route in [
        InterpolationRoute::Koetter,
        InterpolationRoute::Module,
        InterpolationRoute::FactoredKvReencode,
    ] {
        let mut ws = kv_dec.workspace().unwrap();
        let mut list = kv_dec.candidate_list().unwrap();
        for _ in 0..2 {
            decode_kv_with_route(&kv_dec, q1.as_view(), &mut ws, &mut list, route).unwrap();
            decode_kv_with_route(&kv_dec, q2.as_view(), &mut ws, &mut list, route).unwrap();
            for q_w in &q_warmups {
                decode_kv_with_route(&kv_dec, q_w.as_view(), &mut ws, &mut list, route).unwrap();
            }
        }
        assert_eq!(
            count_allocations(|| {
                decode_kv_with_route(&kv_dec, q3.as_view(), &mut ws, &mut list, route).unwrap();
            }),
            0,
            "forced KV route {route:?} allocated"
        );
    }

    // Explicit Interpolator routes
    let interp = Interpolator::new_binary(domain, limits).unwrap();
    let cw1 = encode(interp.points(), &msg1);
    let cw2 = encode(interp.points(), &msg2);
    let make_uniform_mat = |vals: &[Elem<Gf8B>]| {
        let offsets: Vec<usize> = (0..=vals.len()).collect();
        let entries: Vec<Multiplicity<Gf8B>> = vals
            .iter()
            .map(|&symbol| Multiplicity {
                symbol,
                multiplicity: 2,
            })
            .collect();
        (offsets, entries)
    };
    let (uo1, ue1) = make_uniform_mat(&cw1);
    let (uo2, ue2) = make_uniform_mat(&cw2);
    let um1 = MatrixView::new(&uo1, &ue1).unwrap();
    let um2 = MatrixView::new(&uo2, &ue2).unwrap();
    let bounds = InterpolationBounds::for_cost(4, um1.cost(), 6).unwrap();

    for route in [InterpolationRoute::Koetter, InterpolationRoute::Module] {
        let mut ws = interp.workspace().unwrap();
        let mut out = BivariatePolynomial::zero();
        for _ in 0..2 {
            interpolate_with_route(&interp, um1, bounds, &mut ws, &mut out, route).unwrap();
            interpolate_with_route(&interp, um2, bounds, &mut ws, &mut out, route).unwrap();
        }
        assert_eq!(
            count_allocations(|| {
                interpolate_with_route(&interp, um1, bounds, &mut ws, &mut out, route).unwrap();
            }),
            0,
            "forced Interpolator route {route:?} allocated"
        );
    }
}

#[cfg(feature = "curve")]
#[test]
fn curve_gs_kv_and_interpolator_steady_state_do_not_allocate() {
    use fgf::prime::Residue;
    use funcfield::curves;
    use funcfield::divisor::Divisor;
    use funcfield::params::Limits as FfLimits;
    use funcfield::space::EvaluationWorkspace;
    use gs_engine::curve::{Bounds, Geometry, GsDecoder, HardParams, Interpolator, KvDecoder};

    type Gf4 = FiniteField<2, 2, BinaryPoly<0b111>>;
    type Fp5 = FiniteField<5, 1, Residue>;

    let limits = Limits::new(8, 16, 4096, 8_000_000, 16_000_000, 100_000, 32);
    let ff = FfLimits::new();

    // 1. Binary curve GsDecoder (`new_binary` on Hermitian GF(4), full + erasures)
    warm_backend::<Gf4>();
    let h4 = curves::hermitian::<Gf4>(ff).unwrap().into_field();
    let p_inf = h4.infinite_places()[0].clone();
    let places4: Vec<_> = h4
        .rational_places(ff)
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != p_inf.key())
        .collect();
    let sp4 = h4
        .riemann_roch_space(&Divisor::from_place(p_inf.clone(), 3), ff)
        .unwrap();
    let geom4 = Geometry::new(sp4, places4, ff).unwrap();
    let encode_ag = |g: &Geometry<Gf4>, coords: &[Elem<Gf4>]| {
        let mut cw = vec![Elem::<Gf4>::ZERO; g.code_length()];
        let mut ews = EvaluationWorkspace::<Gf4>::new();
        g.evaluation_plan()
            .evaluate_slice_into(coords, &mut ews, &mut cw)
            .unwrap();
        cw
    };
    let c4_a = [
        Elem::<Gf4>::from_index(1).unwrap(),
        Elem::<Gf4>::from_index(2).unwrap(),
        Elem::<Gf4>::from_index(3).unwrap(),
    ];
    let c4_b = [
        Elem::<Gf4>::from_index(3).unwrap(),
        Elem::<Gf4>::from_index(0).unwrap(),
        Elem::<Gf4>::from_index(2).unwrap(),
    ];
    let rx4_a = corrupt(&encode_ag(&geom4, &c4_a), &[0, 4]);
    let rx4_b = corrupt(&encode_ag(&geom4, &c4_b), &[1, 6]);
    let rx4_c = corrupt(&encode_ag(&geom4, &c4_a), &[2, 7]);

    let gs4_params = HardParams::search(&geom4, 2, limits).unwrap();
    let gs4 = GsDecoder::new_binary(geom4.clone(), gs4_params, limits, ff).unwrap();
    let mut gs4_ws = gs4.workspace().unwrap();
    let mut gs4_out = gs4.candidate_list().unwrap();
    for _ in 0..2 {
        gs4.decode_into(&rx4_a, &mut gs4_ws, &mut gs4_out).unwrap();
        gs4.decode_into(&rx4_b, &mut gs4_ws, &mut gs4_out).unwrap();
        gs4.decode_erasures_into(&rx4_a, &[0], &mut gs4_ws, &mut gs4_out)
            .unwrap();
        gs4.decode_erasures_into(&rx4_b, &[5], &mut gs4_ws, &mut gs4_out)
            .unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            let rep = gs4.decode_into(&rx4_c, &mut gs4_ws, &mut gs4_out).unwrap();
            assert!(rep.candidates() >= 1);
        }),
        0,
        "curve binary GsDecoder::decode_into steady-state allocated"
    );
    assert!(gs4_out.iter().any(|c| c.coordinates() == c4_a.as_slice()));

    assert_eq!(
        count_allocations(|| {
            let rep = gs4
                .decode_erasures_into(&rx4_c, &[2], &mut gs4_ws, &mut gs4_out)
                .unwrap();
            assert!(rep.candidates() >= 1);
        }),
        0,
        "curve binary GsDecoder::decode_erasures_into steady-state allocated"
    );

    // 2. Small odd-characteristic GsDecoder (`new` on elliptic F_5)
    warm_backend::<Fp5>();
    let e5 = curves::elliptic::<Fp5>(
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ZERO,
        Elem::<Fp5>::ONE,
        Elem::<Fp5>::ONE,
        ff,
    )
    .unwrap()
    .into_field();
    let inf5 = e5.infinite_places()[0].clone();
    let places5: Vec<_> = e5
        .rational_places(ff)
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != inf5.key())
        .collect();
    let sp5 = e5
        .riemann_roch_space(&Divisor::from_place(inf5, 3), ff)
        .unwrap();
    let geom5 = Geometry::new(sp5, places5, ff).unwrap();
    let encode5 = |coords: &[Elem<Fp5>]| {
        let mut cw = vec![Elem::<Fp5>::ZERO; geom5.code_length()];
        let mut ews = EvaluationWorkspace::<Fp5>::new();
        geom5
            .evaluation_plan()
            .evaluate_slice_into(coords, &mut ews, &mut cw)
            .unwrap();
        cw
    };
    let c5_a = [
        Elem::<Fp5>::from_index(1).unwrap(),
        Elem::<Fp5>::from_index(3).unwrap(),
        Elem::<Fp5>::from_index(2).unwrap(),
    ];
    let c5_b = [
        Elem::<Fp5>::from_index(4).unwrap(),
        Elem::<Fp5>::from_index(1).unwrap(),
        Elem::<Fp5>::from_index(0).unwrap(),
    ];
    let rx5_a = corrupt(&encode5(&c5_a), &[0, 3]);
    let rx5_b = corrupt(&encode5(&c5_b), &[2, 6]);
    let rx5_c = corrupt(&encode5(&c5_a), &[1, 5]);
    let gs5_params = HardParams::search(&geom5, 2, limits).unwrap();
    let gs5 = GsDecoder::new(geom5.clone(), gs5_params, limits, ff).unwrap();
    let mut gs5_ws = gs5.workspace().unwrap();
    let mut gs5_out = gs5.candidate_list().unwrap();
    for _ in 0..2 {
        gs5.decode_into(&rx5_a, &mut gs5_ws, &mut gs5_out).unwrap();
        gs5.decode_into(&rx5_b, &mut gs5_ws, &mut gs5_out).unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            let rep = gs5.decode_into(&rx5_c, &mut gs5_ws, &mut gs5_out).unwrap();
            assert!(rep.candidates() >= 1);
        }),
        0,
        "curve odd-char GsDecoder::decode_into steady-state allocated"
    );
    assert!(gs5_out.iter().any(|c| c.coordinates() == c5_a.as_slice()));

    // 3. Curve KvDecoder (`new_binary` on Hermitian GF(4): dense, sparse, and explicit matrix)
    let build_kv4 = |coords: &[Elem<Gf4>], noisy: &[usize]| {
        let cw = encode_ag(&geom4, coords);
        let mut ll = vec![-6.0_f32; 8 * 4];
        let mut off = vec![0usize];
        let mut ent = Vec::new();
        let om = vec![Omitted::Background(-6.0); 8];
        for (i, &sym) in cw.iter().enumerate() {
            let s = usize::try_from(sym.to_index()).unwrap();
            let alt = (s + 1) % 4;
            if noisy.contains(&i) {
                ll[i * 4 + alt] = 0.0;
                ll[i * 4 + s] = -0.3;
                let mut row = vec![
                    SparseSymbol {
                        symbol: sym,
                        log_likelihood: -0.3,
                    },
                    SparseSymbol {
                        symbol: Elem::<Gf4>::from_index(alt as u128).unwrap(),
                        log_likelihood: 0.0,
                    },
                ];
                row.sort_by_key(|e| e.symbol.to_index());
                ent.extend_from_slice(&row);
            } else {
                ll[i * 4 + s] = 0.0;
                ent.push(SparseSymbol {
                    symbol: sym,
                    log_likelihood: 0.0,
                });
            }
            off.push(ent.len());
        }
        (
            QarySlab::<Gf4>::from_log_likelihoods(&ll).unwrap(),
            off,
            ent,
            om,
        )
    };
    let (s4_1, o4_1, e4_1, om4_1) = build_kv4(&c4_a, &[0, 3]);
    let (s4_2, o4_2, e4_2, om4_2) = build_kv4(&c4_b, &[1, 5]);
    let (s4_3, o4_3, e4_3, om4_3) = build_kv4(&c4_a, &[2, 6]);
    let sp4_1 = SparseView::new(&o4_1, &e4_1, &om4_1).unwrap();
    let sp4_2 = SparseView::new(&o4_2, &e4_2, &om4_2).unwrap();
    let sp4_3 = SparseView::new(&o4_3, &e4_3, &om4_3).unwrap();

    let kv4_cfg = Config::new(3, Budget::Cost(20), Assignment::Greedy);
    let kv4 = KvDecoder::new_binary(geom4.clone(), kv4_cfg, limits, ff).unwrap();
    let mut kv4_ws = kv4.workspace().unwrap();
    let mut kv4_out = kv4.candidate_list().unwrap();
    let mut kv4_mat = kv4.multiplicity_matrix().unwrap();
    for _ in 0..2 {
        kv4.decode_into(s4_1.as_view(), &mut kv4_ws, &mut kv4_out)
            .unwrap();
        kv4.decode_into(s4_2.as_view(), &mut kv4_ws, &mut kv4_out)
            .unwrap();
        kv4.decode_sparse_into(sp4_1, &mut kv4_ws, &mut kv4_out)
            .unwrap();
        kv4.decode_sparse_into(sp4_2, &mut kv4_ws, &mut kv4_out)
            .unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            kv4.decode_into(s4_3.as_view(), &mut kv4_ws, &mut kv4_out)
                .unwrap();
        }),
        0,
        "curve KvDecoder::decode_into steady-state allocated"
    );
    assert_eq!(kv4_out.get(0).unwrap().coordinates(), c4_a.as_slice());

    assert_eq!(
        count_allocations(|| {
            kv4.decode_sparse_into(sp4_3, &mut kv4_ws, &mut kv4_out)
                .unwrap();
        }),
        0,
        "curve KvDecoder::decode_sparse_into steady-state allocated"
    );

    kv4.assign_into(s4_3.as_view(), &mut kv4_ws, &mut kv4_mat)
        .unwrap();
    let m4_view = kv4_mat.as_view();
    assert_eq!(
        count_allocations(|| {
            kv4.decode_matrix_into(m4_view, s4_3.as_view(), &mut kv4_ws, &mut kv4_out)
                .unwrap();
        }),
        0,
        "curve KvDecoder::decode_matrix_into steady-state allocated"
    );

    // 4. Curve Interpolator (pinned filtration + changed inputs)
    let bounds4 = Bounds::for_cost(geom4.genus(), geom4.divisor_degree(), 20, 8).unwrap();
    let interp4 = Interpolator::new(geom4, bounds4, 2, limits, ff).unwrap();
    let mut iws4 = interp4.workspace().unwrap();
    let mut q4 = interp4.interpolant().unwrap();
    let make_m4 = |vals: &[Elem<Gf4>]| {
        let off: Vec<usize> = (0..=vals.len()).collect();
        let ent: Vec<Multiplicity<Gf4>> = vals
            .iter()
            .enumerate()
            .map(|(i, &symbol)| Multiplicity {
                symbol,
                multiplicity: if i % 2 == 0 { 2 } else { 1 },
            })
            .collect();
        (off, ent)
    };
    let (io1, ie1) = make_m4(&rx4_a);
    let (io2, ie2) = make_m4(&rx4_b);
    let (io3, ie3) = make_m4(&rx4_c);
    let im1 = MatrixView::new(&io1, &ie1).unwrap();
    let im2 = MatrixView::new(&io2, &ie2).unwrap();
    let im3 = MatrixView::new(&io3, &ie3).unwrap();
    for _ in 0..2 {
        interp4
            .interpolate_into(im1, bounds4, &mut iws4, &mut q4)
            .unwrap();
        interp4
            .interpolate_into(im2, bounds4, &mut iws4, &mut q4)
            .unwrap();
    }
    assert_eq!(
        count_allocations(|| {
            interp4
                .interpolate_into(im3, bounds4, &mut iws4, &mut q4)
                .unwrap();
        }),
        0,
        "curve Interpolator::interpolate_into steady-state allocated"
    );
}
