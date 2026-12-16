//! Deterministic allocation-failure injection and transactional output preservation tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gs_engine::error::Error;
use gs_engine::gs;
use gs_engine::interpolation::{Interpolator, MatrixView, Multiplicity, MultiplicityMatrix};
use gs_engine::kv::{self, Assignment, Budget, Config, Omitted, SparseSymbol, SparseView};
use gs_engine::list::CandidateList;
use gs_engine::params::{GsParams, InterpolationBounds, Limits};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::{BivariatePolynomial, Polynomial};
use softmetric::qary::QarySlab;

type Gf8B = FiniteField<2, 8, BinaryPoly<AES>>;

struct FailingAllocator;

thread_local! {
    static FAIL_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for FailingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let should_fail = if std::thread::panicking() {
            false
        } else {
            FAIL_AFTER.with(|rem| match rem.get() {
                Some(0) => true,
                Some(n) => {
                    rem.set(Some(n - 1));
                    false
                }
                None => false,
            })
        };
        if should_fail {
            return core::ptr::null_mut();
        }
        // SAFETY:
        // MEMORY VALIDITY & ALIGNMENT
        // SINCE: `GlobalAlloc::alloc` guarantees `layout` has nonzero size and valid
        // power-of-two alignment, and callers treat null as allocation failure.
        // THUS: Forwarding `layout` unchanged to `std::alloc::System::alloc` is sound.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY & ALIGNMENT
        // SINCE: `GlobalAlloc::dealloc` requires `ptr` to have been allocated by
        // `Self::alloc` (which delegates all non-null allocations to `System.alloc`)
        // with the matching `layout`.
        // THUS: Forwarding `(ptr, layout)` unchanged to `std::alloc::System::dealloc` is sound.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static GLOBAL: FailingAllocator = FailingAllocator;

struct FailGuard;

impl Drop for FailGuard {
    fn drop(&mut self) {
        FAIL_AFTER.with(|rem| rem.set(None));
    }
}

fn with_fail_after<R>(allow_allocs: usize, f: impl FnOnce() -> R) -> R {
    FAIL_AFTER.with(|rem| rem.set(Some(allow_allocs)));
    let _guard = FailGuard;
    f()
}

fn warm_tls_and_backend<F: FieldBuffer>() {
    let _ = std::hint::black_box(fgf::backend_for::<F>());
    FAIL_AFTER.with(|rem| rem.set(None));
}

fn candidate_snapshot<F: FieldBuffer>(list: &CandidateList<F>) -> Vec<(Polynomial<F>, String)> {
    list.iter()
        .map(|c| (c.polynomial().clone(), format!("{:?}", c.metrics())))
        .collect()
}

#[test]
fn containers_return_reserve_failed_under_oom() {
    warm_tls_and_backend::<Gf8B>();

    let err = with_fail_after(0, || CandidateList::<Gf8B>::with_capacity(4, 5));
    assert!(matches!(err, Err(Error::ReserveFailed { .. })));

    let err_mat = with_fail_after(0, || MultiplicityMatrix::<Gf8B>::with_capacity(8, 16));
    assert!(matches!(err_mat, Err(Error::ReserveFailed { .. })));
}

#[test]
fn gs_decoder_preserves_output_on_allocation_failure() {
    warm_tls_and_backend::<Gf8B>();
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let points: Vec<Elem<Gf8B>> = (1_u128..=8)
        .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
        .collect();
    let domain = EvaluationDomain::arbitrary(points).unwrap();
    let params = GsParams::search(8, 3, 2, limits).unwrap();
    let decoder = gs::Decoder::new(domain, params, limits).unwrap();

    let msg_seed = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(7).unwrap(),
        Elem::<Gf8B>::from_index(13).unwrap(),
        Elem::<Gf8B>::from_index(29).unwrap(),
    ])
    .unwrap();
    let cw_seed: Vec<Elem<Gf8B>> = decoder
        .points()
        .iter()
        .map(|&x| msg_seed.evaluate(x))
        .collect();

    let mut seed_ws = decoder.workspace().unwrap();
    let mut output = CandidateList::<Gf8B>::with_capacity(1, 3).unwrap();
    decoder
        .decode_into(&cw_seed, &mut seed_ws, &mut output)
        .unwrap();
    let expected_snapshot = candidate_snapshot(&output);
    assert_eq!(expected_snapshot.len(), 1);

    // 1. Cold workspace fails deterministically across early allocations and preserves output.
    let mut rx_target = cw_seed.clone();
    rx_target[0] = rx_target[0].add(Elem::<Gf8B>::ONE);
    rx_target[5] = rx_target[5].add(Elem::<Gf8B>::ONE);
    for fail_at in 0..8 {
        let mut cold_ws = decoder.workspace().unwrap();
        let res = with_fail_after(fail_at, || {
            decoder.decode_into(&rx_target, &mut cold_ws, &mut output)
        });
        assert!(
            matches!(res, Err(Error::ReserveFailed { .. })),
            "expected ReserveFailed at fail_at={fail_at}, got {res:?}"
        );
        assert_eq!(candidate_snapshot(&output), expected_snapshot);
    }

    // 2. Warmed workspace + under-sized output fails at commit_hard and still preserves output!
    // Create received word at distance 2 from two distinct codewords (n=4, k=1 -> two candidates!).
    let dom4 = EvaluationDomain::<Gf8B>::arbitrary(
        (0_u128..4)
            .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
            .collect(),
    )
    .unwrap();
    let dec4 = gs::Decoder::new(dom4, GsParams::search(4, 1, 2, limits).unwrap(), limits).unwrap();
    let c_a = Elem::<Gf8B>::from_index(0x07).unwrap();
    let c_b = Elem::<Gf8B>::from_index(0x09).unwrap();
    let two_cand_rx = [c_a, c_a, c_b, c_b];
    let mut warm_ws = dec4.workspace().unwrap();
    let mut warm_out = dec4.candidate_list().unwrap();
    dec4.decode_into(&two_cand_rx, &mut warm_ws, &mut warm_out)
        .unwrap();
    assert_eq!(warm_out.len(), 2);

    // Output starts with 1 candidate (capacity 1); decoding 2 candidates must grow slots -> fails!
    let mut small_out = CandidateList::<Gf8B>::with_capacity(1, 2).unwrap();
    dec4.decode_into(&[c_a, c_a, c_a, c_a], &mut warm_ws, &mut small_out)
        .unwrap();
    let small_snap = candidate_snapshot(&small_out);
    assert_eq!(small_snap.len(), 1);

    let res = with_fail_after(0, || {
        dec4.decode_into(&two_cand_rx, &mut warm_ws, &mut small_out)
    });
    assert!(matches!(res, Err(Error::ReserveFailed { .. })));
    assert_eq!(candidate_snapshot(&small_out), small_snap);
}

#[test]
fn kv_decoder_preserves_output_on_allocation_failure() {
    warm_tls_and_backend::<Gf8B>();
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let points: Vec<Elem<Gf8B>> = (0_u128..8)
        .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
        .collect();
    let domain = EvaluationDomain::arbitrary(points).unwrap();
    let cfg = Config::new(3, Budget::Sum(12), Assignment::Greedy);
    let decoder = kv::Decoder::new(domain, cfg, limits).unwrap();

    let msg = Polynomial::<Gf8B>::from_coefficients(&[
        Elem::<Gf8B>::from_index(4).unwrap(),
        Elem::<Gf8B>::from_index(12).unwrap(),
        Elem::<Gf8B>::from_index(1).unwrap(),
    ])
    .unwrap();
    let cw: Vec<Elem<Gf8B>> = decoder.points().iter().map(|&x| msg.evaluate(x)).collect();

    let mut dense_ll = vec![-8.0_f32; 8 * 256];
    let mut offsets = vec![0usize];
    let mut entries = Vec::new();
    let mut omitted = Vec::new();
    for (i, &sym) in cw.iter().enumerate() {
        let idx = usize::try_from(sym.to_index()).unwrap();
        dense_ll[i * 256 + idx] = 0.0;
        entries.push(SparseSymbol {
            symbol: sym,
            log_likelihood: 0.0,
        });
        omitted.push(Omitted::Background(-8.0));
        offsets.push(entries.len());
    }
    let slab = QarySlab::<Gf8B>::from_log_likelihoods(&dense_ll).unwrap();
    let sparse = SparseView::new(&offsets, &entries, &omitted).unwrap();

    let mut seed_ws = decoder.workspace().unwrap();
    let mut output = CandidateList::<Gf8B>::with_capacity(1, 3).unwrap();
    decoder
        .decode_into(slab.as_view(), &mut seed_ws, &mut output)
        .unwrap();
    let snap = candidate_snapshot(&output);
    assert_eq!(snap.len(), 1);

    // Cold workspace fails cleanly inside fallible assignment allocations (fail_at = 0..=2)
    // and leaves pre-populated output untouched.
    for fail_at in 0..3 {
        let mut cold_ws = decoder.workspace().unwrap();
        let res_dense = with_fail_after(fail_at, || {
            decoder.decode_into(slab.as_view(), &mut cold_ws, &mut output)
        });
        assert!(
            matches!(res_dense, Err(Error::ReserveFailed { .. })),
            "dense fail_at={fail_at}: {res_dense:?}"
        );
        assert_eq!(candidate_snapshot(&output), snap);

        let mut cold_sp_ws = decoder.workspace().unwrap();
        let res_sparse = with_fail_after(fail_at, || {
            decoder.decode_sparse_into(sparse, &mut cold_sp_ws, &mut output)
        });
        assert!(
            matches!(res_sparse, Err(Error::ReserveFailed { .. })),
            "sparse fail_at={fail_at}: {res_sparse:?}"
        );
        assert_eq!(candidate_snapshot(&output), snap);
    }

    // Warmed workspace + undersized output triggers ReserveFailed in commit_soft!
    let dom4 = EvaluationDomain::<Gf8B>::arbitrary(
        (0_u128..4)
            .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
            .collect(),
    )
    .unwrap();
    let dec4 = kv::Decoder::new(
        dom4,
        Config::new(1, Budget::Sum(4), Assignment::Greedy),
        limits,
    )
    .unwrap();
    let c_a = Elem::<Gf8B>::from_index(0x07).unwrap();
    let _c_b = Elem::<Gf8B>::from_index(0x09).unwrap();
    let mut ll_two = vec![-8.0_f32; 4 * 256];
    for i in 0..4usize {
        ll_two[i * 256 + 0x07] = if i < 2 { 0.0 } else { -1.5 };
        ll_two[i * 256 + 0x09] = if i >= 2 { 0.0 } else { -1.5 };
    }
    let two_slab = QarySlab::<Gf8B>::from_log_likelihoods(&ll_two).unwrap();
    let one_slab = QarySlab::<Gf8B>::certain(&[c_a, c_a, c_a, c_a]).unwrap();
    let mut warm4 = dec4.workspace().unwrap();
    let mut tmp4 = dec4.candidate_list().unwrap();
    dec4.decode_into(two_slab.as_view(), &mut warm4, &mut tmp4)
        .unwrap();
    assert_eq!(tmp4.len(), 2);

    let mut small4 = CandidateList::<Gf8B>::with_capacity(1, 2).unwrap();
    dec4.decode_into(one_slab.as_view(), &mut warm4, &mut small4)
        .unwrap();
    let snap4 = candidate_snapshot(&small4);
    assert_eq!(snap4.len(), 1);

    let commit_err = with_fail_after(0, || {
        dec4.decode_into(two_slab.as_view(), &mut warm4, &mut small4)
    });
    assert!(matches!(commit_err, Err(Error::ReserveFailed { .. })));
    assert_eq!(candidate_snapshot(&small4), snap4);
}

#[test]
fn interpolator_preserves_output_on_allocation_failure() {
    warm_tls_and_backend::<Gf8B>();
    let limits = Limits::new(8, 16, 4096, 2_000_000, 8_000_000, 100_000, 32);
    let points: Vec<Elem<Gf8B>> = (1_u128..=8)
        .map(|i| Elem::<Gf8B>::from_index(i).unwrap())
        .collect();
    let domain = EvaluationDomain::arbitrary(points).unwrap();
    let interp = Interpolator::new(domain, limits).unwrap();

    let offsets: Vec<usize> = (0..=8).collect();
    let entries: Vec<Multiplicity<Gf8B>> = (0..8)
        .map(|i| Multiplicity {
            symbol: Elem::<Gf8B>::from_index((i as u128 * 5 + 3) % 256).unwrap(),
            multiplicity: 2,
        })
        .collect();
    let view = MatrixView::new(&offsets, &entries).unwrap();
    let bounds = InterpolationBounds::for_cost(2, view.cost(), 6).unwrap();

    let sentinel = BivariatePolynomial::from_y_coefficients(vec![
        Polynomial::<Gf8B>::from_coefficients(&[
            Elem::<Gf8B>::from_index(42).unwrap(),
            Elem::<Gf8B>::from_index(77).unwrap(),
        ])
        .unwrap(),
    ]);
    let mut output = sentinel.clone();

    for fail_at in 0..8 {
        let mut cold_ws = interp.workspace().unwrap();
        let res = with_fail_after(fail_at, || {
            interp.interpolate_into(view, bounds, &mut cold_ws, &mut output)
        });
        assert!(
            matches!(res, Err(Error::ReserveFailed { .. })),
            "interp fail_at={fail_at}: {res:?}"
        );
        assert_eq!(output, sentinel);
    }

    // Warmed workspace fails inside commit_bivariate staging and preserves sentinel output.
    let mut warm_ws = interp.workspace().unwrap();
    let mut scratch_out = BivariatePolynomial::zero();
    interp
        .interpolate_into(view, bounds, &mut warm_ws, &mut scratch_out)
        .unwrap();

    let res = with_fail_after(0, || {
        interp.interpolate_into(view, bounds, &mut warm_ws, &mut output)
    });
    assert!(matches!(res, Err(Error::ReserveFailed { .. })));
    assert_eq!(output, sentinel);
}
